"""True O(1) multi-lane Welford streaming engine for optical sensor telemetry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from tomato_grading.features import ALL_FEATURE_COLUMNS, EPSILON

ENCODER_MODULO = 65536


def encoder_delta_u16(start: int, end: int) -> int:
    """Compute forward 16-bit belt encoder displacement handling wrap-around."""
    return (end - start) % ENCODER_MODULO


@dataclass(frozen=True, slots=True)
class RawSensorSlice:
    """Single 17-column telemetry slice emitted by the line-scan optical sensor."""

    channel_id: int
    frame_id: int
    total_frames: int
    enc_timestamp: int
    transit_len: int
    enc_eject_trigger: int
    nozzle_id: int
    status_flag: int
    ir1: int
    ir2: int
    green: int
    red: int
    blue: int
    ir3: int
    sat: int
    hue: int
    validity_flag: int

    @classmethod
    def from_row(cls, row: Sequence[str | int]) -> RawSensorSlice:
        """Parse a 17-element raw CSV row into a typed RawSensorSlice."""
        if len(row) != 17:
            raise ValueError(f"Expected 17 sensor columns, got {len(row)}")
        vals = [int(str(cell).strip()) for cell in row]
        return cls(
            channel_id=vals[0],
            frame_id=vals[1],
            total_frames=vals[2],
            enc_timestamp=vals[3],
            transit_len=vals[4],
            enc_eject_trigger=vals[5],
            nozzle_id=vals[6],
            status_flag=vals[7],
            ir1=vals[8],
            ir2=vals[9],
            green=vals[10],
            red=vals[11],
            blue=vals[12],
            ir3=vals[13],
            sat=vals[14],
            hue=vals[15],
            validity_flag=vals[16],
        )


@dataclass(slots=True)
class WelfordStats:
    """Exact O(1) memory online mean and sample variance accumulator."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def reset(self) -> None:
        """Reset accumulator state for the next fruit transit."""
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        """Incorporate a single scalar observation in O(1) time and space."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        """Sample variance (ddof=1), returning 0.0 when fewer than 2 samples exist."""
        if self.count < 2:
            return 0.0
        return self.m2 / (self.count - 1)

    @property
    def std(self) -> float:
        """Sample standard deviation (ddof=1), returning 0.0 for n < 2."""
        return math.sqrt(max(0.0, self.variance))


@dataclass(frozen=True, slots=True)
class CompletedTransit:
    """Finalized fruit transit emitted when a lane completes or flushes."""

    channel_id: int
    nozzle_id: int
    total_frames: int
    raw_slices_seen: int
    valid_slices: int
    enc_start: int
    enc_end: int
    enc_span_steps: int
    enc_eject_trigger: int
    transit_len: int
    status_flag_mask: int
    truncated_transit: bool
    non_monotonic_frame: bool
    features: dict[str, float]

    @property
    def is_valid_fruit(self) -> bool:
        """True if at least one slice passed the optical validity gatekeeper."""
        return self.valid_slices > 0


class LaneAccumulator:
    """Fixed O(1)-memory state machine tracking one physical optical lane."""

    __slots__ = (
        "_active",
        "_blue",
        "_channel_id",
        "_enc_eject_trigger",
        "_enc_end",
        "_enc_start",
        "_g_chrom",
        "_green",
        "_hue",
        "_ir1",
        "_ir2",
        "_ir3",
        "_last_frame_id",
        "_nir_vis_ndvi",
        "_non_monotonic_frame",
        "_nozzle_id",
        "_peak_hue",
        "_peak_ir2",
        "_peak_ir3_ir2_ratio",
        "_peak_rg_ndvi",
        "_r_chrom",
        "_raw_slices_seen",
        "_red",
        "_rg_ndvi",
        "_sat",
        "_status_flag_mask",
        "_total_frames",
        "_transit_len",
        "_valid_slices",
    )

    def __init__(self, channel_id: int) -> None:
        self._channel_id = channel_id
        self._active = False
        self._nozzle_id = 0
        self._total_frames = 0
        self._raw_slices_seen = 0
        self._valid_slices = 0
        self._last_frame_id = 0
        self._non_monotonic_frame = False
        self._enc_start = 0
        self._enc_end = 0
        self._enc_eject_trigger = 0
        self._transit_len = 0
        self._status_flag_mask = 0
        self._peak_ir2 = -1
        self._peak_hue = 0.0
        self._peak_rg_ndvi = 0.0
        self._peak_ir3_ir2_ratio = 0.0

        self._ir1 = WelfordStats()
        self._ir2 = WelfordStats()
        self._green = WelfordStats()
        self._red = WelfordStats()
        self._blue = WelfordStats()
        self._ir3 = WelfordStats()
        self._sat = WelfordStats()
        self._hue = WelfordStats()
        self._r_chrom = WelfordStats()
        self._g_chrom = WelfordStats()
        self._rg_ndvi = WelfordStats()
        self._nir_vis_ndvi = WelfordStats()

    @property
    def is_active(self) -> bool:
        """True while a fruit transit is currently open on this lane."""
        return self._active

    def reset(self) -> None:
        """Clear accumulator state for a fresh fruit transit."""
        self._active = False
        self._nozzle_id = 0
        self._total_frames = 0
        self._raw_slices_seen = 0
        self._valid_slices = 0
        self._last_frame_id = 0
        self._non_monotonic_frame = False
        self._enc_start = 0
        self._enc_end = 0
        self._enc_eject_trigger = 0
        self._transit_len = 0
        self._status_flag_mask = 0
        self._peak_ir2 = -1
        self._peak_hue = 0.0
        self._peak_rg_ndvi = 0.0
        self._peak_ir3_ir2_ratio = 0.0

        self._ir1.reset()
        self._ir2.reset()
        self._green.reset()
        self._red.reset()
        self._blue.reset()
        self._ir3.reset()
        self._sat.reset()
        self._hue.reset()
        self._r_chrom.reset()
        self._g_chrom.reset()
        self._rg_ndvi.reset()
        self._nir_vis_ndvi.reset()

    def update(self, raw_slice: RawSensorSlice) -> None:
        """Ingest one slice into the O(1) accumulator."""
        if not self._active:
            self._active = True
            self._channel_id = raw_slice.channel_id
            self._nozzle_id = raw_slice.nozzle_id
            self._total_frames = raw_slice.total_frames
            self._enc_start = raw_slice.enc_timestamp
            self._enc_eject_trigger = raw_slice.enc_eject_trigger
            self._transit_len = raw_slice.transit_len
        elif raw_slice.frame_id != self._last_frame_id + 1:
            self._non_monotonic_frame = True

        self._last_frame_id = raw_slice.frame_id
        self._raw_slices_seen += 1
        self._enc_end = raw_slice.enc_timestamp
        self._status_flag_mask |= raw_slice.status_flag

        if raw_slice.validity_flag != 0:
            return

        self._valid_slices += 1
        ir1 = float(raw_slice.ir1)
        ir2 = float(raw_slice.ir2)
        green = float(raw_slice.green)
        red = float(raw_slice.red)
        blue = float(raw_slice.blue)
        ir3 = float(raw_slice.ir3)
        sat = float(raw_slice.sat)
        hue = float(raw_slice.hue)

        self._ir1.update(ir1)
        self._ir2.update(ir2)
        self._green.update(green)
        self._red.update(red)
        self._blue.update(blue)
        self._ir3.update(ir3)
        self._sat.update(sat)
        self._hue.update(hue)

        vis_sum = red + green + blue + EPSILON
        r_chrom = red / vis_sum
        g_chrom = green / vis_sum
        rg_ndvi = (red - green) / (red + green + EPSILON)
        nir_vis_ndvi = (ir1 - red) / (ir1 + red + EPSILON)

        self._r_chrom.update(r_chrom)
        self._g_chrom.update(g_chrom)
        self._rg_ndvi.update(rg_ndvi)
        self._nir_vis_ndvi.update(nir_vis_ndvi)

        if raw_slice.ir2 > self._peak_ir2:
            self._peak_ir2 = raw_slice.ir2
            self._peak_hue = hue
            self._peak_rg_ndvi = rg_ndvi
            self._peak_ir3_ir2_ratio = ir3 / (ir2 + EPSILON)

    def finalize(self, *, truncated: bool = False) -> CompletedTransit:
        """Emit CompletedTransit features and reset the lane accumulator."""
        if not self._active:
            raise RuntimeError(f"Cannot finalize inactive lane {self._channel_id}")

        features: dict[str, float] = {}
        if self._valid_slices > 0:
            red_green_ratio = self._red.mean / (self._green.mean + EPSILON)
            ir1_ir2_ratio = self._ir1.mean / (self._ir2.mean + EPSILON)
            ir3_ir2_ratio = self._ir3.mean / (self._ir2.mean + EPSILON)
            valid_slice_ratio = float(self._valid_slices) / float(max(1, self._total_frames))

            features = {
                "transit_len": float(self._transit_len),
                "valid_slices": float(self._valid_slices),
                "valid_slice_ratio": valid_slice_ratio,
                "ir1_mean": self._ir1.mean,
                "ir2_mean": self._ir2.mean,
                "green_mean": self._green.mean,
                "red_mean": self._red.mean,
                "blue_mean": self._blue.mean,
                "ir3_mean": self._ir3.mean,
                "sat_mean": self._sat.mean,
                "hue_mean": self._hue.mean,
                "ir1_std": self._ir1.std,
                "ir2_std": self._ir2.std,
                "green_std": self._green.std,
                "red_std": self._red.std,
                "blue_std": self._blue.std,
                "ir3_std": self._ir3.std,
                "sat_std": self._sat.std,
                "hue_std": self._hue.std,
                "red_green_ratio": red_green_ratio,
                "ir1_ir2_ratio": ir1_ir2_ratio,
                "ir3_ir2_ratio": ir3_ir2_ratio,
                "r_chromaticity_mean": self._r_chrom.mean,
                "r_chromaticity_std": self._r_chrom.std,
                "g_chromaticity_mean": self._g_chrom.mean,
                "g_chromaticity_std": self._g_chrom.std,
                "rg_ndvi_mean": self._rg_ndvi.mean,
                "rg_ndvi_std": self._rg_ndvi.std,
                "nir_vis_ndvi_mean": self._nir_vis_ndvi.mean,
                "nir_vis_ndvi_std": self._nir_vis_ndvi.std,
                "peak_hue": self._peak_hue,
                "peak_rg_ndvi": self._peak_rg_ndvi,
                "peak_ir3_ir2_ratio": self._peak_ir3_ir2_ratio,
            }
            # Ensure exact canonical feature schema coverage
            if tuple(features) != ALL_FEATURE_COLUMNS:
                features = {col: features[col] for col in ALL_FEATURE_COLUMNS}

        transit = CompletedTransit(
            channel_id=self._channel_id,
            nozzle_id=self._nozzle_id,
            total_frames=self._total_frames,
            raw_slices_seen=self._raw_slices_seen,
            valid_slices=self._valid_slices,
            enc_start=self._enc_start,
            enc_end=self._enc_end,
            enc_span_steps=encoder_delta_u16(self._enc_start, self._enc_end),
            enc_eject_trigger=self._enc_eject_trigger,
            transit_len=self._transit_len,
            status_flag_mask=self._status_flag_mask,
            truncated_transit=truncated,
            non_monotonic_frame=self._non_monotonic_frame,
            features=features,
        )
        self.reset()
        return transit


class MultiLaneStreamProcessor:
    """Multi-lane optical sorter stream processor maintaining O(1) state per channel_id."""

    def __init__(self) -> None:
        self._lanes: dict[int, LaneAccumulator] = {}

    def _get_lane(self, channel_id: int) -> LaneAccumulator:
        lane = self._lanes.get(channel_id)
        if lane is None:
            lane = LaneAccumulator(channel_id)
            self._lanes[channel_id] = lane
        return lane

    def push_slice(self, raw_slice: RawSensorSlice) -> tuple[CompletedTransit, ...]:
        """
        Process one telemetry slice and emit any completed transits immediately.

        If a new rising edge (frame_id == 1) arrives while a prior transit is
        still open on the same channel, the prior incomplete transit is flushed
        with truncated_transit=True before ingesting the new fruit.
        """
        lane = self._get_lane(raw_slice.channel_id)
        emitted: list[CompletedTransit] = []

        if lane.is_active and raw_slice.frame_id == 1:
            emitted.append(lane.finalize(truncated=True))

        lane.update(raw_slice)

        if raw_slice.frame_id >= raw_slice.total_frames:
            emitted.append(lane.finalize(truncated=False))

        return tuple(emitted)

    def flush_all(self) -> tuple[CompletedTransit, ...]:
        """Flush any open lane accumulators at end-of-stream."""
        emitted: list[CompletedTransit] = []
        for channel_id in sorted(self._lanes):
            lane = self._lanes[channel_id]
            if lane.is_active:
                emitted.append(lane.finalize(truncated=True))
        return tuple(emitted)
