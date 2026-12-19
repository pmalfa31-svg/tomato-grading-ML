/* Interactive Optical Conveyor Digital Twin — WebAssembly + Deterministic FP32 PLC Runtime */
(function () {
  "use strict";

  const EPSILON = 1e-5;
  const DEFAULT_STD_MIN_TRANSIT_LEN = 12.0;
  const DEFAULT_CHR_MAX_TRANSIT_LEN = 12.0;
  const STANDARD_ANCHORS = [0.0, 25.0, 50.0, 75.0, 100.0];

  const GRADE_SWATCH_FALLBACK = {
    0: "#2ea043",
    1: "#9bb830",
    2: "#e89c25",
    3: "#eb5a28",
    4: "#d62828",
    5: "#f4c430",
    6: "#d92525",
    7: "#2f6f4e",
  };

  const SCOPE_CHANNELS = [
    { key: "ir1", label: "IR1", color: "#a855f7", max: 2600 },
    { key: "ir2", label: "IR2", color: "#c084fc", max: 2600 },
    { key: "red", label: "RED", color: "#ef4444", max: 2600 },
    { key: "green", label: "GREEN", color: "#22c55e", max: 2600 },
    { key: "blue", label: "BLUE", color: "#38bdf8", max: 2600 },
    { key: "ir3", label: "IR3", color: "#f59e0b", max: 2600 },
    { key: "hue", label: "HUE", color: "#22d3ee", max: 255 },
    { key: "rgNdvi", label: "RG-NDVI", color: "#fb7185", signed: true },
  ];

  /* ---------------- O(1) Welford Online Slice Accumulator ---------------- */

  class WelfordStats {
    constructor() {
      this.count = 0;
      this.mean = 0.0;
      this.m2 = 0.0;
    }

    reset() {
      this.count = 0;
      this.mean = 0.0;
      this.m2 = 0.0;
    }

    update(value) {
      this.count += 1;
      const delta = value - this.mean;
      this.mean += delta / this.count;
      const delta2 = value - this.mean;
      this.m2 += delta * delta2;
    }

    get std() {
      if (this.count < 2) {
        return 0.0;
      }
      const variance = this.m2 / (this.count - 1);
      return variance > 0.0 ? Math.sqrt(variance) : 0.0;
    }
  }

  class LaneAccumulator {
    constructor(channelId) {
      this.channelId = channelId;
      this.ir1 = new WelfordStats();
      this.ir2 = new WelfordStats();
      this.green = new WelfordStats();
      this.red = new WelfordStats();
      this.blue = new WelfordStats();
      this.ir3 = new WelfordStats();
      this.sat = new WelfordStats();
      this.hue = new WelfordStats();
      this.rChrom = new WelfordStats();
      this.gChrom = new WelfordStats();
      this.rgNdvi = new WelfordStats();
      this.nirVisNdvi = new WelfordStats();
      this.reset();
    }

    reset() {
      this.active = false;
      this.nozzleId = 0;
      this.totalFrames = 0;
      this.rawSlicesSeen = 0;
      this.validSlices = 0;
      this.lastFrameId = 0;
      this.encStart = 0;
      this.encEnd = 0;
      this.encEjectTrigger = 0;
      this.transitLen = 0;
      this.statusFlagMask = 0;
      this.peakIr2 = -1;
      this.peakHue = 0.0;
      this.peakRgNdvi = 0.0;
      this.peakIr3Ir2Ratio = 0.0;

      this.ir1.reset();
      this.ir2.reset();
      this.green.reset();
      this.red.reset();
      this.blue.reset();
      this.ir3.reset();
      this.sat.reset();
      this.hue.reset();
      this.rChrom.reset();
      this.gChrom.reset();
      this.rgNdvi.reset();
      this.nirVisNdvi.reset();
    }

    pushRawRow(row) {
      const channelId = row[0] | 0;
      const frameId = row[1] | 0;
      const totalFrames = row[2] | 0;
      const encTimestamp = row[3] | 0;
      const transitLen = row[4] | 0;
      const encEjectTrigger = row[5] | 0;
      const nozzleId = row[6] | 0;
      const statusFlag = row[7] | 0;
      const ir1 = Number(row[8]);
      const ir2 = Number(row[9]);
      const green = Number(row[10]);
      const red = Number(row[11]);
      const blue = Number(row[12]);
      const ir3 = Number(row[13]);
      const sat = Number(row[14]);
      const hue = Number(row[15]);
      const validityFlag = row[16] | 0;

      if (!this.active) {
        this.active = true;
        this.channelId = channelId;
        this.nozzleId = nozzleId;
        this.totalFrames = totalFrames;
        this.encStart = encTimestamp;
        this.encEjectTrigger = encEjectTrigger;
        this.transitLen = transitLen;
        this.peakIr2 = -1;
      }

      this.lastFrameId = frameId;
      this.rawSlicesSeen += 1;
      this.encEnd = encTimestamp;
      this.statusFlagMask |= statusFlag;

      const rgNdvi = (red - green) / (red + green + EPSILON);

      if (validityFlag === 0) {
        this.validSlices += 1;
        this.ir1.update(ir1);
        this.ir2.update(ir2);
        this.green.update(green);
        this.red.update(red);
        this.blue.update(blue);
        this.ir3.update(ir3);
        this.sat.update(sat);
        this.hue.update(hue);

        const visSum = red + green + blue + EPSILON;
        const rChrom = red / visSum;
        const gChrom = green / visSum;
        const nirVisNdvi = (ir1 - red) / (ir1 + red + EPSILON);

        this.rChrom.update(rChrom);
        this.gChrom.update(gChrom);
        this.rgNdvi.update(rgNdvi);
        this.nirVisNdvi.update(nirVisNdvi);

        if (ir2 > this.peakIr2) {
          this.peakIr2 = ir2;
          this.peakHue = hue;
          this.peakRgNdvi = rgNdvi;
          this.peakIr3Ir2Ratio = ir3 / (ir2 + EPSILON);
        }
      }

      return {
        frameId,
        totalFrames,
        validityFlag,
        validSlices: this.validSlices,
        ir1,
        ir2,
        green,
        red,
        blue,
        ir3,
        sat,
        hue,
        rgNdvi,
      };
    }

    extractAll33Features() {
      const totalF = this.totalFrames > 0 ? this.totalFrames : 1;
      const out = new Float64Array(33);
      out[0] = this.transitLen;
      out[1] = this.validSlices;
      out[2] = this.validSlices / totalF;

      out[3] = this.ir1.mean;
      out[4] = this.ir2.mean;
      out[5] = this.green.mean;
      out[6] = this.red.mean;
      out[7] = this.blue.mean;
      out[8] = this.ir3.mean;
      out[9] = this.sat.mean;
      out[10] = this.hue.mean;

      out[11] = this.ir1.std;
      out[12] = this.ir2.std;
      out[13] = this.green.std;
      out[14] = this.red.std;
      out[15] = this.blue.std;
      out[16] = this.ir3.std;
      out[17] = this.sat.std;
      out[18] = this.hue.std;

      out[19] = this.red.mean / (this.green.mean + EPSILON);
      out[20] = this.ir1.mean / (this.ir2.mean + EPSILON);
      out[21] = this.ir3.mean / (this.ir2.mean + EPSILON);

      out[22] = this.rChrom.mean;
      out[23] = this.rChrom.std;
      out[24] = this.gChrom.mean;
      out[25] = this.gChrom.std;
      out[26] = this.rgNdvi.mean;
      out[27] = this.rgNdvi.std;
      out[28] = this.nirVisNdvi.mean;
      out[29] = this.nirVisNdvi.std;

      out[30] = this.peakHue;
      out[31] = this.peakRgNdvi;
      out[32] = this.peakIr3Ir2Ratio;
      return out;
    }
  }

  /* ---------------- Preorder FP32 Tree Forest Evaluator ---------------- */

  class PreorderForestFp32 {
    constructor(rawForest) {
      this.nTrees = rawForest.n_trees | 0;
      this.nClasses = rawForest.n_classes | 0;
      this.nFeatures = rawForest.n_features | 0;
      this.classIds = Int32Array.from(rawForest.class_ids);
      this.treeRoots = Uint16Array.from(rawForest.tree_roots);
      this.thresholds = Float32Array.from(rawForest.thresholds);
      this.featureIndices = Int16Array.from(rawForest.feature_indices);
      this.rightOrLeaf = Uint16Array.from(rawForest.right_or_leaf);
      this.leafProbs = Float32Array.from(rawForest.leaf_probs_flat);
      this._outBuf = new Float32Array(this.nClasses);
    }

    predictProba(featuresF32) {
      const out = this._outBuf;
      out.fill(0.0);
      const nTrees = this.nTrees;
      const nClasses = this.nClasses;
      const roots = this.treeRoots;
      const thresholds = this.thresholds;
      const featIdxArr = this.featureIndices;
      const rightOrLeaf = this.rightOrLeaf;
      const leaves = this.leafProbs;

      for (let t = 0; t < nTrees; t++) {
        let nodeIdx = roots[t];
        for (;;) {
          const fIdx = featIdxArr[nodeIdx];
          if (fIdx < 0) {
            const leafOffset = rightOrLeaf[nodeIdx] * nClasses;
            for (let c = 0; c < nClasses; c++) {
              out[c] = Math.fround(out[c] + leaves[leafOffset + c]);
            }
            break;
          }
          if (featuresF32[fIdx] <= thresholds[nodeIdx]) {
            nodeIdx += 1;
          } else {
            nodeIdx = rightOrLeaf[nodeIdx];
          }
        }
      }

      const invTrees = Math.fround(1.0 / nTrees);
      const result = {};
      for (let c = 0; c < nClasses; c++) {
        out[c] = Math.fround(out[c] * invTrees);
        result[this.classIds[c]] = out[c];
      }
      return result;
    }
  }

  /* ---------------- PLC Sorting Decision Engine ---------------- */

  function describeRipenessColor(ripenessPct, batchMode) {
    if (batchMode === "cherry" || ripenessPct === null || ripenessPct === undefined) {
      return null;
    }
    if (ripenessPct < 15.0) return "Green";
    if (ripenessPct < 40.0) return "Yellow-Green";
    if (ripenessPct < 65.0) return "Orange-Yellow";
    if (ripenessPct < 85.0) return "Red-Orange";
    return "Full Red";
  }

  function checkBatchSizeConsistency(
    batchMode,
    transitLen,
    stdMinLen = DEFAULT_STD_MIN_TRANSIT_LEN,
    chrMaxLen = DEFAULT_CHR_MAX_TRANSIT_LEN
  ) {
    if (batchMode === "standard") {
      return transitLen > stdMinLen;
    }
    return transitLen <= chrMaxLen;
  }

  function formatFloatingReasonBadge(reason, batchMode) {
    switch (reason) {
      case "below_min_ripeness":
        return "< MIN RIPENESS";
      case "above_max_ripeness":
        return "> MAX RIPENESS";
      case "grade_excluded":
        return batchMode === "cherry" ? "CULTIVAR EXCLUDED" : "CULTIVAR EXCLUDED";
      case "batch_size_anomaly":
        return "SIZE ANOMALY";
      case "low_confidence":
        return "LOW CONFIDENCE";
      case "invalid_scan":
        return "INVALID SCAN";
      default:
        return "KEEP";
    }
  }

  function evaluateSortingDecision(batchMode, classProbsMap, transitLen, validSlices, recipe, gradeById) {
    const gradeIds = batchMode === "standard" ? [0, 1, 2, 3, 4] : [5, 6, 7];
    let totalProb = 0.0;
    for (const gid of gradeIds) {
      const p = Number(classProbsMap[gid] ?? classProbsMap[String(gid)] ?? 0.0);
      if (p > 0.0) totalProb += p;
    }
    if (totalProb <= 0.0) totalProb = 1.0;

    let bestGradeId = gradeIds[0];
    let bestProb = -1.0;
    let weightedRipeness = 0.0;

    for (let idx = 0; idx < gradeIds.length; idx++) {
      const gid = gradeIds[idx];
      const rawP = Number(classProbsMap[gid] ?? classProbsMap[String(gid)] ?? 0.0);
      const normP = (rawP > 0.0 ? rawP : 0.0) / totalProb;
      if (normP > bestProb) {
        bestProb = normP;
        bestGradeId = gid;
      }
      if (batchMode === "standard") {
        weightedRipeness += normP * STANDARD_ANCHORS[idx];
      }
    }

    const ripenessPct =
      batchMode === "standard" ? Math.max(0.0, Math.min(100.0, weightedRipeness)) : null;
    const ripenessStage = describeRipenessColor(ripenessPct, batchMode);
    const gradeSpec = gradeById[bestGradeId];
    const sizeAnomaly = !checkBatchSizeConsistency(
      batchMode,
      transitLen,
      recipe.standardMinTransitLen,
      recipe.cherryMaxTransitLen
    );

    const makeOutcome = (action, reason) => ({
      action,
      reason,
      reasonBadge: formatFloatingReasonBadge(reason, batchMode),
      predictedGradeId: bestGradeId,
      predictedCode: gradeSpec ? gradeSpec.code : `GRADE_${bestGradeId}`,
      predictedLabel: gradeSpec ? gradeSpec.color_label : String(bestGradeId),
      swatchHex: gradeSpec ? gradeSpec.swatch_hex : GRADE_SWATCH_FALLBACK[bestGradeId],
      ripenessPct,
      ripenessStage,
      confidence: bestProb,
      sizeAnomaly,
      transitLen,
      validSlices,
    });

    if (validSlices <= 0 || transitLen <= 0.0) {
      return makeOutcome("eject", "invalid_scan");
    }
    if (sizeAnomaly && recipe.ejectOnSizeAnomaly) {
      return makeOutcome("eject", "batch_size_anomaly");
    }
    if (bestProb < recipe.minConfidence) {
      return makeOutcome("eject", "low_confidence");
    }
    if ((recipe.allowedGradesMask & (1 << bestGradeId)) === 0) {
      return makeOutcome("eject", "grade_excluded");
    }
    if (batchMode === "standard") {
      if (ripenessPct < recipe.minRipenessPct) {
        return makeOutcome("eject", "below_min_ripeness");
      }
      if (ripenessPct > recipe.maxRipenessPct) {
        return makeOutcome("eject", "above_max_ripeness");
      }
    }
    return makeOutcome("keep", "none");
  }

  /* ---------------- Main Digital Twin Application ---------------- */

  function buildEmbeddedFallbackBundle() {
    const taxonomy = [
      { grade_id: 0, code: "STD_GREEN", color_label: "Green", swatch_hex: "#2ea043", batch_mode: "standard", ripeness_anchor_pct: 0.0, description: "Unripe green standard tomato." },
      { grade_id: 1, code: "STD_BREAKER", color_label: "Yellow-Green", swatch_hex: "#9bb830", batch_mode: "standard", ripeness_anchor_pct: 25.0, description: "Early breaker stage." },
      { grade_id: 2, code: "STD_TURNING", color_label: "Orange-Yellow", swatch_hex: "#e89c25", batch_mode: "standard", ripeness_anchor_pct: 50.0, description: "Mid-turning fruit." },
      { grade_id: 3, code: "STD_LIGHT_RED", color_label: "Red-Orange", swatch_hex: "#eb5a28", batch_mode: "standard", ripeness_anchor_pct: 75.0, description: "Pre-ripe retail stage." },
      { grade_id: 4, code: "STD_MATURE_RED", color_label: "Full Red", swatch_hex: "#d62828", batch_mode: "standard", ripeness_anchor_pct: 100.0, description: "Fully ripe red tomato." },
      { grade_id: 5, code: "CHR_YELLOW", color_label: "Yellow", swatch_hex: "#f4c430", batch_mode: "cherry", ripeness_anchor_pct: null, description: "Yellow cherry cultivar." },
      { grade_id: 6, code: "CHR_RED", color_label: "Red", swatch_hex: "#d92525", batch_mode: "cherry", ripeness_anchor_pct: null, description: "Red cherry cultivar." },
      { grade_id: 7, code: "CHR_DARK_GREEN", color_label: "Dark Green Specialty", swatch_hex: "#2f6f4e", batch_mode: "cherry", ripeness_anchor_pct: null, description: "Dark-green mottled gourmet cherry." },
    ];
    const presets = [
      { recipe_id: "canning_sauce_red", name: "Canning / Sauce — Full Red Only (>= 90%)", description: "Keep Full Red tomatoes (>= 90% ripeness).", batch_mode: "standard", min_ripeness_pct: 90.0, max_ripeness_pct: 100.0, allowed_grades_mask: 24, allowed_grade_ids: [3, 4], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "retail_ready_red_orange", name: "Retail Ready — Red-Orange & Full Red (>= 70%)", description: "Keep Red-Orange and Full Red (>= 70% ripeness).", batch_mode: "standard", min_ripeness_pct: 70.0, max_ripeness_pct: 100.0, allowed_grades_mask: 28, allowed_grade_ids: [2, 3, 4], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "standard_commercial", name: "Standard Commercial — Orange-Yellow to Full Red (>= 40%)", description: "Keep >= 40% ripeness.", batch_mode: "standard", min_ripeness_pct: 40.0, max_ripeness_pct: 100.0, allowed_grades_mask: 28, allowed_grade_ids: [2, 3, 4], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "export_long_shelf_life", name: "Export Shelf-Life — Orange-Yellow & Red-Orange (40%–85%)", description: "Cold-chain export band (40%–85%).", batch_mode: "standard", min_ripeness_pct: 40.0, max_ripeness_pct: 85.0, allowed_grades_mask: 12, allowed_grade_ids: [2, 3], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "cherry_red_only", name: "Cherry — Red Cultivar Only", description: "Keep only Red Cherry.", batch_mode: "cherry", min_ripeness_pct: null, max_ripeness_pct: null, allowed_grades_mask: 64, allowed_grade_ids: [6], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "cherry_yellow_only", name: "Cherry — Yellow Cultivar Only", description: "Keep only Yellow Cherry.", batch_mode: "cherry", min_ripeness_pct: null, max_ripeness_pct: null, allowed_grades_mask: 32, allowed_grade_ids: [5], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "cherry_dark_green_specialty", name: "Cherry — Dark Green Specialty Only", description: "Keep Dark Green Mottled Cherry.", batch_mode: "cherry", min_ripeness_pct: null, max_ripeness_pct: null, allowed_grades_mask: 128, allowed_grade_ids: [7], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "cherry_red_yellow_mix", name: "Cherry — Red + Yellow Mix", description: "Keep Red and Yellow Cherry.", batch_mode: "cherry", min_ripeness_pct: null, max_ripeness_pct: null, allowed_grades_mask: 96, allowed_grade_ids: [5, 6], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
      { recipe_id: "cherry_gourmet_trio", name: "Cherry — Gourmet Trio (Red + Yellow + Dark Green)", description: "Keep all three cherry cultivars.", batch_mode: "cherry", min_ripeness_pct: null, max_ripeness_pct: null, allowed_grades_mask: 224, allowed_grade_ids: [5, 6, 7], min_confidence: 0.0, eject_on_size_anomaly: true, standard_min_transit_len: 12.0, cherry_max_transit_len: 12.0 },
    ];
    /* Preorder tree splitting on rg_ndvi_mean (feature idx 0 in fallback) */
    const stdForest = {
      n_trees: 1, n_classes: 5, n_features: 1, class_ids: [0, 1, 2, 3, 4], tree_roots: [0],
      thresholds: [-0.2, 0.0, -0.08, 0.0, 0.08, 0.0, 0.25, 0.0, 0.0],
      feature_indices: [0, -1, 0, -1, 0, -1, 0, -1, -1],
      right_or_leaf: [2, 0, 4, 1, 6, 2, 8, 3, 4],
      leaf_probs_flat: [
        0.92, 0.08, 0, 0, 0,
        0.08, 0.84, 0.08, 0, 0,
        0, 0.08, 0.84, 0.08, 0,
        0, 0, 0.08, 0.84, 0.08,
        0, 0, 0, 0.06, 0.94,
      ],
    };
    const chrForest = {
      n_trees: 1, n_classes: 3, n_features: 1, class_ids: [5, 6, 7], tree_roots: [0],
      thresholds: [-0.05, 0.0, 0.18, 0.0, 0.0],
      feature_indices: [0, -1, 0, -1, -1],
      right_or_leaf: [2, 2, 4, 0, 1],
      leaf_probs_flat: [0.92, 0.04, 0.04, 0.04, 0.94, 0.02, 0.04, 0.02, 0.94],
    };
    const profiles = [
      [0, "standard", 22, 620, 1320, 320, 45],
      [1, "standard", 23, 880, 1120, 310, 36],
      [2, "standard", 24, 1260, 1180, 295, 25],
      [3, "standard", 24, 1540, 1020, 270, 15],
      [4, "standard", 26, 1880, 890, 240, 7],
      [5, "cherry", 10, 1380, 1240, 280, 28],
      [6, "cherry", 10, 1790, 910, 235, 8],
      [7, "cherry", 11, 740, 1060, 260, 48],
    ];
    const transits = profiles.map(([gid, mode, tLen, r, g, b, hue], idx) => ({
      transit_id: `seed_${idx}`,
      campaign_id: "local_preview_seed",
      true_grade_id: gid,
      batch_mode: mode,
      transit_len: tLen,
      valid_slices: 8,
      slices: Array.from({ length: 8 }, (_, s) => [
        idx % 3, s + 1, 8, 1000 + s * 3, tLen, 1040, idx % 3, 0,
        1650, 1520, g, r, b, 1380, 180, hue, 0,
      ]),
    }));
    const gradeCounts = [59, 33, 34, 38, 104, 8, 7, 8];
    const campaign_fruits = [];
    gradeCounts.forEach((cnt, gid) => {
      const isStd = gid <= 4;
      const probs = {};
      if (isStd) {
        for (let c = 0; c <= 4; c++) probs[String(c)] = c === gid ? 0.92 : 0.02;
      } else {
        for (let c = 5; c <= 7; c++) probs[String(c)] = c === gid ? 0.94 : 0.03;
      }
      for (let i = 0; i < cnt; i++) {
        campaign_fruits.push({
          campaign_id: "preview",
          true_grade_id: gid,
          batch_mode: isStd ? "standard" : "cherry",
          transit_len: isStd ? 22.0 : 10.0,
          valid_slices: 8,
          class_probs: probs,
        });
      }
    });
    return {
      feature_schema: { model_feature_indices: [26] },
      memory_profile: { total_rom_bytes: 28672, total_nodes: 2140 },
      taxonomy,
      presets,
      forests: { standard: stdForest, cherry: chrForest },
      transits,
      campaign_fruits,
    };
  }

  function bootDigitalTwin() {
    let bundle = window.TG_PLC_BUNDLE;
    const missingBanner = document.getElementById("bundle-missing-banner");
    if (!bundle || !bundle.forests || !bundle.transits) {
      if (missingBanner) missingBanner.classList.remove("hidden");
      bundle = buildEmbeddedFallbackBundle();
    }

    const gradeById = {};
    for (const spec of bundle.taxonomy) {
      gradeById[spec.grade_id] = spec;
    }

    const modelFeatureIndices = Int32Array.from(bundle.feature_schema.model_feature_indices);
    const nModelFeatures = modelFeatureIndices.length;
    const featureBufF32 = new Float32Array(nModelFeatures);

    const fp32Forests = {
      standard: new PreorderForestFp32(bundle.forests.standard),
      cherry: new PreorderForestFp32(bundle.forests.cherry),
    };

    /* Dual Runtime State (WASM optional upgrade over HTTP/HTTPS) */
    const wasmRuntime = {
      ready: false,
      module: null,
      featPtr: 0,
      probPtr: 0,
      engineBytes: 0,
      laneBytes: 0,
      nodeBytes: 8,
    };

    function predictProbaActiveRuntime(batchMode, featuresF32) {
      const t0 = performance.now();
      let probsMap;
      if (wasmRuntime.ready && wasmRuntime.module) {
        const mod = wasmRuntime.module;
        mod.HEAPF32.set(featuresF32, wasmRuntime.featPtr >> 2);
        if (batchMode === "standard") {
          mod._tg_predict_standard(wasmRuntime.featPtr, wasmRuntime.probPtr);
          const base = wasmRuntime.probPtr >> 2;
          probsMap = {
            0: mod.HEAPF32[base],
            1: mod.HEAPF32[base + 1],
            2: mod.HEAPF32[base + 2],
            3: mod.HEAPF32[base + 3],
            4: mod.HEAPF32[base + 4],
          };
        } else {
          mod._tg_predict_cherry(wasmRuntime.featPtr, wasmRuntime.probPtr);
          const base = wasmRuntime.probPtr >> 2;
          probsMap = {
            5: mod.HEAPF32[base],
            6: mod.HEAPF32[base + 1],
            7: mod.HEAPF32[base + 2],
          };
        }
      } else {
        probsMap = fp32Forests[batchMode].predictProba(featuresF32);
      }
      const elapsedUs = Math.max(0.4, (performance.now() - t0) * 1000.0);
      return { probsMap, elapsedUs };
    }

    function updateHardwareHeaderBadges() {
      const runtimeBadge = document.getElementById("runtime-badge");
      const romBadge = document.getElementById("rom-footprint-badge");
      const totalRomKb = (bundle.memory_profile.total_rom_bytes / 1024.0).toFixed(1);
      const totalNodes = bundle.memory_profile.total_nodes;

      if (wasmRuntime.ready) {
        runtimeBadge.textContent = "RUNTIME: C99 WEBASSEMBLY (tomato_plc.wasm)";
        runtimeBadge.classList.remove("runtime-fp32");
        runtimeBadge.classList.add("runtime-wasm");
        romBadge.textContent =
          `FLASH ROM: ${totalRomKb} KB • ${totalNodes} NODES (${wasmRuntime.nodeBytes}B) • LANE RAM: ${wasmRuntime.laneBytes}B`;
      } else {
        runtimeBadge.textContent = "RUNTIME: DETERMINISTIC FP32 PLC ENGINE";
        runtimeBadge.classList.add("runtime-fp32");
        runtimeBadge.classList.remove("runtime-wasm");
        romBadge.textContent =
          `FLASH ROM: ${totalRomKb} KB • ${totalNodes} PREORDER NODES (8B) • O(1) WELFORD`;
      }
    }

    function tryLoadOptionalWasmRuntime() {
      const proto = window.location.protocol;
      if (proto !== "http:" && proto !== "https:") {
        return;
      }
      const script = document.createElement("script");
      script.src = "./tomato_plc.js";
      script.async = true;
      script.onload = async () => {
        if (typeof window.createTomatoPlcModule !== "function") {
          return;
        }
        try {
          const mod = await window.createTomatoPlcModule({
            locateFile: (file) => `./${file}`,
          });
          const featPtr = mod._malloc(nModelFeatures * 4);
          const probPtr = mod._malloc(5 * 4);
          wasmRuntime.module = mod;
          wasmRuntime.featPtr = featPtr;
          wasmRuntime.probPtr = probPtr;
          wasmRuntime.engineBytes = mod._tg_sizeof_engine();
          wasmRuntime.laneBytes = mod._tg_sizeof_lane_state();
          wasmRuntime.nodeBytes = mod._tg_sizeof_tree_node();
          wasmRuntime.ready = true;
          updateHardwareHeaderBadges();
          window.addEventListener("pagehide", () => {
            if (wasmRuntime.ready && wasmRuntime.module) {
              wasmRuntime.module._free(wasmRuntime.featPtr);
              wasmRuntime.module._free(wasmRuntime.probPtr);
              wasmRuntime.ready = false;
            }
          });
        } catch (_err) {
          /* Seamless fallback to deterministic FP32 engine */
        }
      };
      script.onerror = () => {
        /* tomato_plc.js not present; keep deterministic FP32 PLC engine */
      };
      document.head.appendChild(script);
    }

    function resolveDossierButton() {
      const btn = document.getElementById("btn-dossier");
      if (!btn) return;
      const proto = window.location.protocol;
      if (proto === "file:") {
        btn.href = "../reports/technical_report_bundle.html";
        return;
      }
      if (proto === "http:" || proto === "https:") {
        fetch("./report.html", { method: "HEAD" })
          .then((res) => {
            if (res.ok) {
              btn.href = "./report.html";
              return null;
            }
            return fetch("../reports/technical_report_bundle.html", { method: "HEAD" });
          })
          .then((fallbackRes) => {
            if (!fallbackRes) return;
            if (fallbackRes.ok) {
              btn.href = "../reports/technical_report_bundle.html";
            } else {
              btn.classList.add("hidden");
            }
          })
          .catch(() => {
            btn.href = "../reports/technical_report_bundle.html";
          });
      }
    }

    /* ---------------- Recipe & Telemetry State ---------------- */

    const transitsByMode = {
      standard: bundle.transits.filter((t) => t.batch_mode === "standard"),
      cherry: bundle.transits.filter((t) => t.batch_mode === "cherry"),
    };

    const presetsById = {};
    for (const p of bundle.presets) {
      presetsById[p.recipe_id] = p;
    }

    const state = {
      batchMode: "standard",
      activePresetId: "retail_ready_red_orange",
      recipe: {
        recipeId: "retail_ready_red_orange",
        name: "Retail Ready — Red-Orange & Full Red (>= 70%)",
        batchMode: "standard",
        minRipenessPct: 70.0,
        maxRipenessPct: 100.0,
        allowedGradesMask: 0x1c,
        minConfidence: 0.0,
        ejectOnSizeAnomaly: true,
        standardMinTransitLen: DEFAULT_STD_MIN_TRANSIT_LEN,
        cherryMaxTransitLen: DEFAULT_CHR_MAX_TRANSIT_LEN,
      },
      cherrySelectedIds: new Set([5, 6, 7]),
      running: true,
      stepSinglePending: false,
      speedMultiplier: 1.0,
      beltOffsetPx: 0.0,
      encoderTicks: 1024,
      spawnCooldown: 0.15,
      transitCursor: { standard: 0, cherry: 0 },
      fruitSeq: 0,
      fruits: [],
      airPuffs: [],
      floatingBadges: [],
      nozzleFlash: [0.0, 0.0, 0.0],
      nozzleKeepGlow: [0.0, 0.0, 0.0],
      cratePulse: 0.0,
      chutePulse: 0.0,
      beltCounters: {
        scanned: 0,
        kept: 0,
        ejected: 0,
        anomalies: 0,
      },
      lastInferenceUs: 1.2,
      eventLog: [],
    };

    /* ---------------- Oscilloscope Initialization ---------------- */

    const scopeDom = {};
    function initOscilloscopeDom() {
      const container = document.getElementById("oscilloscope-bars");
      container.innerHTML = "";
      for (const ch of SCOPE_CHANNELS) {
        const col = document.createElement("div");
        col.className = "scope-ch";
        col.innerHTML = `
          <span class="scope-val" id="sval-${ch.key}">--</span>
          <div class="scope-bar-well">
            <div class="scope-bar-fill" id="sbar-${ch.key}" style="background:${ch.color};"></div>
          </div>
          <span class="scope-label">${ch.label}</span>
        `;
        container.appendChild(col);
        scopeDom[ch.key] = {
          val: col.querySelector(`#sval-${ch.key}`),
          bar: col.querySelector(`#sbar-${ch.key}`),
          spec: ch,
        };
      }
    }

    function updateOscilloscope(sliceInfo, laneIdx) {
      const metaEl = document.getElementById("scope-slice-meta");
      const gateEl = document.getElementById("scope-gate-badge");
      metaEl.textContent =
        `LANE 0${laneIdx + 1} • SLICE ${sliceInfo.frameId}/${sliceInfo.totalFrames} • WELFORD N=${sliceInfo.validSlices}`;

      if (sliceInfo.validityFlag === 0) {
        gateEl.textContent = "GATE: VALID (0)";
        gateEl.className = "gate-badge valid";
      } else {
        gateEl.textContent = `GATE: MASKED (${sliceInfo.validityFlag})`;
        gateEl.className = "gate-badge masked";
      }

      for (const ch of SCOPE_CHANNELS) {
        const entry = scopeDom[ch.key];
        const rawVal = sliceInfo[ch.key];
        let pct;
        if (ch.signed) {
          pct = Math.max(4, Math.min(100, ((rawVal + 1.0) * 0.5) * 100.0));
          entry.val.textContent = (rawVal >= 0 ? "+" : "") + rawVal.toFixed(2);
        } else {
          pct = Math.max(4, Math.min(100, (rawVal / ch.max) * 100.0));
          entry.val.textContent = Math.round(rawVal).toString();
        }
        entry.bar.style.height = `${pct.toFixed(1)}%`;
      }
    }

    /* ---------------- Recipe Controls & Presets UI ---------------- */

    function describeActiveRecipeText(recipe) {
      if (recipe.batchMode === "standard") {
        const minS = describeRipenessColor(recipe.minRipenessPct, "standard");
        const maxS = describeRipenessColor(recipe.maxRipenessPct, "standard");
        if (recipe.maxRipenessPct >= 100.0) {
          return `KEEP >= ${Math.round(recipe.minRipenessPct)}% (${minS} to ${maxS})`;
        }
        return `KEEP ${Math.round(recipe.minRipenessPct)}%–${Math.round(recipe.maxRipenessPct)}% (${minS} to ${maxS})`;
      }
      const names = [5, 6, 7]
        .filter((gid) => (recipe.allowedGradesMask & (1 << gid)) !== 0)
        .map((gid) => gradeById[gid].color_label);
      return `KEEP CULTIVARS: ${names.join(" + ")}`;
    }

    function renderPresetButtons() {
      const container = document.getElementById("preset-buttons");
      container.innerHTML = "";
      const modePresets = bundle.presets.filter((p) => p.batch_mode === state.batchMode);
      for (const preset of modePresets) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className =
          "preset-btn" + (state.activePresetId === preset.recipe_id ? " active" : "");
        btn.innerHTML = `
          <span class="preset-btn-title">${preset.name}</span>
          <span class="preset-btn-desc">${preset.description}</span>
        `;
        btn.addEventListener("click", () => applyPreset(preset.recipe_id));
        container.appendChild(btn);
      }
    }

    function renderCherryCards() {
      const container = document.getElementById("cherry-cards-grid");
      container.innerHTML = "";
      for (const gid of [5, 6, 7]) {
        const spec = gradeById[gid];
        const isSelected = (state.recipe.allowedGradesMask & (1 << gid)) !== 0;
        const card = document.createElement("button");
        card.type = "button";
        card.className = "cherry-card" + (isSelected ? " selected" : "");
        const mottledClass = gid === 7 ? " mottled" : "";
        card.innerHTML = `
          <div class="cherry-card-left">
            <span class="cherry-swatch${mottledClass}" style="background:${spec.swatch_hex};"></span>
            <div>
              <div class="cherry-card-title">${spec.color_label}</div>
              <div class="cherry-card-sub">${spec.description}</div>
            </div>
          </div>
          <span class="cherry-state-pill">${isSelected ? "KEEP" : "EJECT"}</span>
        `;
        card.addEventListener("click", () => toggleCherryGrade(gid));
        container.appendChild(card);
      }
    }

    function renderPlcRegisters() {
      const r = state.recipe;
      const maskHex = "0x" + (r.allowedGradesMask & 0xff).toString(16).toUpperCase().padStart(2, "0");
      document.getElementById("plc-mask-badge").textContent = `MASK ${maskHex}`;
      document.getElementById("recipe-summary-pill").textContent = describeActiveRecipeText(r);

      const regs = [
        ["batch_mode", r.batchMode === "standard" ? "0 (STANDARD)" : "1 (CHERRY)"],
        ["allowed_mask", maskHex],
        ["min_ripeness", r.batchMode === "standard" ? `${r.minRipenessPct.toFixed(1)}%` : "-1.0 (OFF)"],
        ["max_ripeness", r.batchMode === "standard" ? `${r.maxRipenessPct.toFixed(1)}%` : "-1.0 (OFF)"],
        ["size_guard", r.ejectOnSizeAnomaly ? "1 (ENABLED)" : "0 (BYPASS)"],
        ["transit_gate", r.batchMode === "standard" ? "> 12.0 steps" : "<= 12.0 steps"],
      ];
      const grid = document.getElementById("plc-register-grid");
      grid.innerHTML = regs
        .map(
          ([k, v]) =>
            `<div class="reg-cell"><span class="reg-key">${k}</span><span class="reg-val">${v}</span></div>`
        )
        .join("");
    }

    function syncRecipeControlsUi() {
      const isStd = state.batchMode === "standard";
      document.getElementById("tab-mode-standard").classList.toggle("active", isStd);
      document.getElementById("tab-mode-standard").setAttribute("aria-selected", String(isStd));
      document.getElementById("tab-mode-cherry").classList.toggle("active", !isStd);
      document.getElementById("tab-mode-cherry").setAttribute("aria-selected", String(!isStd));

      document.getElementById("standard-recipe-panel").classList.toggle("hidden", !isStd);
      document.getElementById("cherry-recipe-panel").classList.toggle("hidden", isStd);

      document.getElementById("size-guard-desc").textContent = isStd
        ? "Eject Standard transit_len <= 12 encoder steps (cherry-sized intrusion)"
        : "Eject Cherry transit_len > 12 encoder steps (standard-sized intrusion)";
      document.getElementById("toggle-size-guard").checked = state.recipe.ejectOnSizeAnomaly;

      if (isStd) {
        const minPct = state.recipe.minRipenessPct;
        const maxPct = state.recipe.maxRipenessPct;
        document.getElementById("slider-min-pct").value = String(minPct);
        document.getElementById("slider-max-pct").value = String(maxPct);
        document.getElementById("min-pct-label").textContent =
          `${Math.round(minPct)}% • ${describeRipenessColor(minPct, "standard")}`;
        document.getElementById("max-pct-label").textContent =
          `${Math.round(maxPct)}% • ${describeRipenessColor(maxPct, "standard")}`;

        const winEl = document.getElementById("spectrum-active-window");
        winEl.style.left = `${minPct}%`;
        winEl.style.width = `${Math.max(1.5, maxPct - minPct)}%`;
      } else {
        renderCherryCards();
      }

      renderPresetButtons();
      renderPlcRegisters();
      reEvaluateInFlightScannedFruits();
      update291CampaignAnalytics();
    }

    function applyPreset(presetId) {
      const p = presetsById[presetId];
      if (!p) return;
      const modeChanged = p.batch_mode !== state.batchMode;
      state.batchMode = p.batch_mode;
      state.activePresetId = p.recipe_id;
      state.recipe = {
        recipeId: p.recipe_id,
        name: p.name,
        batchMode: p.batch_mode,
        minRipenessPct: p.min_ripeness_pct !== null ? Number(p.min_ripeness_pct) : 0.0,
        maxRipenessPct: p.max_ripeness_pct !== null ? Number(p.max_ripeness_pct) : 100.0,
        allowedGradesMask: p.allowed_grades_mask,
        minConfidence: p.min_confidence,
        ejectOnSizeAnomaly: state.recipe.ejectOnSizeAnomaly,
        standardMinTransitLen: p.standard_min_transit_len,
        cherryMaxTransitLen: p.cherry_max_transit_len,
      };
      if (p.batch_mode === "cherry") {
        state.cherrySelectedIds = new Set(p.allowed_grade_ids);
      }
      if (modeChanged) {
        clearBeltForModeSwitch();
      }
      syncRecipeControlsUi();
    }

    function toggleCherryGrade(gradeId) {
      const currentMask = state.recipe.allowedGradesMask & 0xe0;
      const bit = 1 << gradeId;
      let nextMask = currentMask ^ bit;
      if ((nextMask & 0xe0) === 0) {
        return; /* Keep at least one cherry cultivar active */
      }
      state.activePresetId = null;
      state.recipe.recipeId = "custom_cherry";
      state.recipe.allowedGradesMask = nextMask;
      syncRecipeControlsUi();
    }

    function handleRipenessSliderInput(changedWhich) {
      let minVal = Number(document.getElementById("slider-min-pct").value);
      let maxVal = Number(document.getElementById("slider-max-pct").value);
      if (changedWhich === "min" && minVal > maxVal) {
        maxVal = minVal;
      } else if (changedWhich === "max" && maxVal < minVal) {
        minVal = maxVal;
      }
      state.activePresetId = null;
      state.recipe.recipeId = "custom_standard";
      state.recipe.minRipenessPct = minVal;
      state.recipe.maxRipenessPct = maxVal;
      /* Enable all 5 standard grade bits so continuous ripeness window governs 0%..100% smoothly */
      state.recipe.allowedGradesMask = 0x1f;
      syncRecipeControlsUi();
    }

    function reEvaluateInFlightScannedFruits() {
      for (const fruit of state.fruits) {
        if (fruit.scanned && !fruit.actuated && fruit.probsMap) {
          fruit.decision = evaluateSortingDecision(
            state.batchMode,
            fruit.probsMap,
            fruit.transitLen,
            fruit.validSlices,
            state.recipe,
            gradeById
          );
        }
      }
    }

    /* ---------------- Instant 291-Fruit Campaign Yield & Agreement KPIs ---------------- */

    function evaluateOracleTruthAction(item, recipe) {
      const oracleProbs = {};
      oracleProbs[item.true_grade_id] = 1.0;
      return evaluateSortingDecision(
        item.batch_mode,
        oracleProbs,
        item.transit_len,
        item.valid_slices,
        recipe,
        gradeById
      );
    }

    function update291CampaignAnalytics() {
      const allFruits = bundle.campaign_fruits;
      const modeFruits = allFruits.filter((f) => f.batch_mode === state.batchMode);
      const otherMode = state.batchMode === "standard" ? "cherry" : "standard";
      const otherDefaultPreset =
        otherMode === "cherry" ? presetsById.cherry_gourmet_trio : presetsById.retail_ready_red_orange;
      const otherRecipe = {
        batchMode: otherMode,
        minRipenessPct: otherDefaultPreset.min_ripeness_pct ?? 0.0,
        maxRipenessPct: otherDefaultPreset.max_ripeness_pct ?? 100.0,
        allowedGradesMask: otherDefaultPreset.allowed_grades_mask,
        minConfidence: 0.0,
        ejectOnSizeAnomaly: state.recipe.ejectOnSizeAnomaly,
        standardMinTransitLen: DEFAULT_STD_MIN_TRANSIT_LEN,
        cherryMaxTransitLen: DEFAULT_CHR_MAX_TRANSIT_LEN,
      };

      let kept = 0;
      let ejected = 0;
      let specAgree = 0;
      let exactGradeCorrect = 0;

      const gradeIds = state.batchMode === "standard" ? [0, 1, 2, 3, 4] : [5, 6, 7];
      const perGrade = {};
      for (const gid of gradeIds) {
        perGrade[gid] = { total: 0, kept: 0, ejected: 0 };
      }

      for (const item of modeFruits) {
        const plcDec = evaluateSortingDecision(
          state.batchMode,
          item.class_probs,
          item.transit_len,
          item.valid_slices,
          state.recipe,
          gradeById
        );
        const oracleDec = evaluateOracleTruthAction(item, state.recipe);

        if (plcDec.action === "keep") {
          kept += 1;
          perGrade[item.true_grade_id].kept += 1;
        } else {
          ejected += 1;
          perGrade[item.true_grade_id].ejected += 1;
        }
        perGrade[item.true_grade_id].total += 1;

        if (plcDec.action === oracleDec.action) {
          specAgree += 1;
        }
        if (plcDec.predictedGradeId === item.true_grade_id) {
          exactGradeCorrect += 1;
        }
      }

      let otherKept = 0;
      for (const item of allFruits) {
        if (item.batch_mode === otherMode) {
          const d = evaluateSortingDecision(
            otherMode,
            item.class_probs,
            item.transit_len,
            item.valid_slices,
            otherRecipe,
            gradeById
          );
          if (d.action === "keep") otherKept += 1;
        }
      }

      const totalMode = modeFruits.length;
      const yieldPct = totalMode > 0 ? (kept / totalMode) * 100.0 : 0.0;
      const agreePct = totalMode > 0 ? (specAgree / totalMode) * 100.0 : 0.0;
      const accPct = totalMode > 0 ? (exactGradeCorrect / totalMode) * 100.0 : 0.0;
      const fleetKept = kept + otherKept;
      const fleetPct = allFruits.length > 0 ? (fleetKept / allFruits.length) * 100.0 : 0.0;

      document.getElementById("campaign-mode-scope").textContent =
        state.batchMode === "standard"
          ? `ACTIVE LOT: ${totalMode} STANDARD FRUITS (OF 291)`
          : `ACTIVE LOT: ${totalMode} CHERRY FRUITS (OF 291)`;

      document.getElementById("kpi-campaign-yield").textContent = `${yieldPct.toFixed(1)}%`;
      document.getElementById("kpi-campaign-counts").textContent =
        `${kept} kept / ${ejected} ejected (${totalMode} lot)`;

      document.getElementById("kpi-spec-agreement").textContent = `${agreePct.toFixed(1)}%`;
      document.getElementById("kpi-spec-detail").textContent =
        `${specAgree}/${totalMode} match buyer ground truth`;

      document.getElementById("kpi-optical-accuracy").textContent = `${accPct.toFixed(1)}%`;
      document.getElementById("kpi-accuracy-detail").textContent =
        `${exactGradeCorrect}/${totalMode} exact optical stage/cultivar`;

      document.getElementById("kpi-fleet-yield").textContent = `${fleetPct.toFixed(1)}%`;
      document.getElementById("kpi-fleet-detail").textContent =
        `${fleetKept}/${allFruits.length} combined 291-fruit campaign`;

      /* Per-Grade Stacked Bars */
      const listEl = document.getElementById("grade-breakdown-list");
      listEl.innerHTML = gradeIds
        .map((gid) => {
          const spec = gradeById[gid];
          const b = perGrade[gid];
          const keepW = b.total > 0 ? ((b.kept / b.total) * 100.0).toFixed(1) : "0.0";
          const anchorTxt =
            spec.ripeness_anchor_pct !== null ? ` (${spec.ripeness_anchor_pct}%)` : "";
          return `
            <div class="grade-row">
              <div class="grade-row-head">
                <span class="grade-row-name">
                  <span class="grade-swatch-dot" style="background:${spec.swatch_hex};"></span>
                  ${spec.color_label}${anchorTxt}
                </span>
                <span class="grade-row-counts">${b.kept} keep / ${b.ejected} eject (n=${b.total})</span>
              </div>
              <div class="stacked-bar">
                <div class="stacked-keep" style="width:${keepW}%;"></div>
              </div>
            </div>
          `;
        })
        .join("");

      drawYieldAndAgreementCurve(modeFruits);
    }

    function drawYieldAndAgreementCurve(modeFruits) {
      const canvas = document.getElementById("yield-curve-canvas");
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const padL = 40;
      const padR = 16;
      const padT = 18;
      const padB = 28;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;

      /* Grid lines */
      ctx.strokeStyle = "#1d2b3f";
      ctx.lineWidth = 1;
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#7a90ab";
      for (const yPct of [0, 25, 50, 75, 100]) {
        const y = padT + plotH * (1 - yPct / 100);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
        ctx.fillText(`${yPct}%`, 6, y + 3);
      }

      const titleEl = document.getElementById("curve-title");
      if (state.batchMode === "standard") {
        titleEl.textContent =
          "268-FRUIT STANDARD RIPENESS SWEEP: YIELD (GREEN) & SPEC AGREEMENT (CYAN)";

        const minX = padL + (state.recipe.minRipenessPct / 100) * plotW;
        const maxX = padL + (state.recipe.maxRipenessPct / 100) * plotW;
        ctx.fillStyle = "rgba(34, 211, 238, 0.11)";
        ctx.fillRect(minX, padT, Math.max(2, maxX - minX), plotH);
        ctx.strokeStyle = "rgba(34, 211, 238, 0.7)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(minX, padT);
        ctx.lineTo(minX, padT + plotH);
        ctx.moveTo(maxX, padT);
        ctx.lineTo(maxX, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        const steps = [];
        for (let thresh = 0; thresh <= 100; thresh += 5) {
          const probeRecipe = {
            ...state.recipe,
            minRipenessPct: thresh,
            maxRipenessPct: state.recipe.maxRipenessPct >= thresh ? state.recipe.maxRipenessPct : 100.0,
            allowedGradesMask: 0x1f,
          };
          let kCount = 0;
          let aCount = 0;
          for (const item of modeFruits) {
            const pd = evaluateSortingDecision(
              "standard",
              item.class_probs,
              item.transit_len,
              item.valid_slices,
              probeRecipe,
              gradeById
            );
            const od = evaluateOracleTruthAction(item, probeRecipe);
            if (pd.action === "keep") kCount += 1;
            if (pd.action === od.action) aCount += 1;
          }
          steps.push({
            thresh,
            yieldPct: (kCount / modeFruits.length) * 100,
            agreePct: (aCount / modeFruits.length) * 100,
          });
        }

        /* Yield curve */
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        steps.forEach((pt, idx) => {
          const x = padL + (pt.thresh / 100) * plotW;
          const y = padT + plotH * (1 - pt.yieldPct / 100);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        /* Agreement curve */
        ctx.strokeStyle = "#22d3ee";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        steps.forEach((pt, idx) => {
          const x = padL + (pt.thresh / 100) * plotW;
          const y = padT + plotH * (1 - pt.agreePct / 100);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        ctx.fillStyle = "#8ea2bc";
        for (const xTick of [0, 25, 50, 75, 100]) {
          const x = padL + (xTick / 100) * plotW;
          ctx.fillText(`${xTick}%`, x - 10, h - 8);
        }
      } else {
        titleEl.textContent = "23-FRUIT CHERRY CULTIVAR MATRIX: PER-CULTIVAR KEEP RATE & PURITY";
        const cultivars = [5, 6, 7];
        const colW = plotW / 3;
        cultivars.forEach((gid, idx) => {
          const spec = gradeById[gid];
          const sub = modeFruits.filter((f) => f.true_grade_id === gid);
          let k = 0;
          for (const item of sub) {
            const pd = evaluateSortingDecision(
              "cherry",
              item.class_probs,
              item.transit_len,
              item.valid_slices,
              state.recipe,
              gradeById
            );
            if (pd.action === "keep") k += 1;
          }
          const pct = sub.length > 0 ? (k / sub.length) * 100 : 0;
          const barW = Math.min(54, colW * 0.48);
          const bx = padL + idx * colW + (colW - barW) * 0.5;
          const bh = (pct / 100) * plotH;
          const by = padT + plotH - bh;

          ctx.fillStyle = spec.swatch_hex;
          ctx.fillRect(bx, by, barW, Math.max(2, bh));
          ctx.strokeStyle = "rgba(255,255,255,0.35)";
          ctx.strokeRect(bx, by, barW, Math.max(2, bh));

          ctx.fillStyle = "#edf3fb";
          ctx.fillText(`${pct.toFixed(0)}%`, bx + 12, Math.max(padT + 10, by - 5));
          ctx.fillStyle = "#8ea2bc";
          ctx.fillText(spec.color_label.slice(0, 12), bx - 6, h - 8);
        });
      }
    }

    /* ---------------- Conveyor Simulation & Multi-Lane Physics ---------------- */

    const STAGE_W = 1080;
    const STAGE_H = 380;
    const BELT_LEFT = 22;
    const BELT_RIGHT = 805;
    const SCAN_X = 415;
    const EJECT_X = 690;
    const LANE_CENTERS_Y = [94, 188, 282];
    const LANE_HEIGHT = 76;
    const BASE_BELT_PX_PER_SEC = 135.0;

    function computeFruitRadiusPx(batchMode, transitLen) {
      if (batchMode === "cherry") {
        if (transitLen > DEFAULT_CHR_MAX_TRANSIT_LEN) {
          return 19.5; /* Oversized anomaly inside cherry lot */
        }
        return Math.max(12.0, Math.min(15.0, 10.0 + transitLen * 0.36));
      }
      if (transitLen <= DEFAULT_STD_MIN_TRANSIT_LEN) {
        return 13.5; /* Cherry-sized anomaly inside standard lot */
      }
      return Math.max(19.0, Math.min(25.5, 14.5 + transitLen * 0.34));
    }

    function pickLeastBusyLane() {
      const laneOrder = [0, 1, 2].sort((a, b) => {
        const minXa = state.fruits
          .filter((f) => f.laneIdx === a)
          .reduce((acc, f) => Math.min(acc, f.x), 9999);
        const minXb = state.fruits
          .filter((f) => f.laneIdx === b)
          .reduce((acc, f) => Math.min(acc, f.x), 9999);
        return minXb - minXa;
      });
      const bestLane = laneOrder[0];
      const nearestX = state.fruits
        .filter((f) => f.laneIdx === bestLane)
        .reduce((acc, f) => Math.min(acc, f.x), 9999);
      return nearestX > BELT_LEFT + 95 ? bestLane : -1;
    }

    function spawnFruitOnBelt(forceLane) {
      const pool = transitsByMode[state.batchMode];
      if (!pool || pool.length === 0) return false;
      const laneIdx = forceLane !== undefined ? forceLane : pickLeastBusyLane();
      if (laneIdx < 0) return false;

      const cursor = state.transitCursor[state.batchMode] % pool.length;
      state.transitCursor[state.batchMode] = (cursor + 1) % pool.length;
      const sample = pool[cursor];
      const trueSpec = gradeById[sample.true_grade_id];
      const radius = computeFruitRadiusPx(state.batchMode, sample.transit_len);

      state.fruitSeq += 1;
      state.fruits.push({
        id: state.fruitSeq,
        laneIdx,
        sample,
        trueSpec,
        swatchHex: trueSpec ? trueSpec.swatch_hex : GRADE_SWATCH_FALLBACK[sample.true_grade_id],
        radius,
        rotSeed: (state.fruitSeq * 1.37) % (Math.PI * 2),
        x: BELT_LEFT + radius + 4,
        y: LANE_CENTERS_Y[laneIdx],
        vx: BASE_BELT_PX_PER_SEC,
        vy: 0.0,
        accumulator: new LaneAccumulator(laneIdx),
        slicesFed: 0,
        scanningNow: false,
        scanned: false,
        actuated: false,
        deflecting: false,
        probsMap: null,
        transitLen: sample.transit_len,
        validSlices: sample.valid_slices,
        decision: null,
      });

      document.getElementById("active-campaign-tag").textContent =
        `CAMPAIGN: ${sample.campaign_id.toUpperCase()} • ${sample.slices.length} SLICES`;
      return true;
    }

    function finalizeFruitScan(fruit) {
      const slices = fruit.sample.slices;
      while (fruit.slicesFed < slices.length) {
        const info = fruit.accumulator.pushRawRow(slices[fruit.slicesFed]);
        fruit.slicesFed += 1;
        updateOscilloscope(info, fruit.laneIdx);
      }

      const all33 = fruit.accumulator.extractAll33Features();
      for (let k = 0; k < nModelFeatures; k++) {
        featureBufF32[k] = all33[modelFeatureIndices[k]];
      }

      const { probsMap, elapsedUs } = predictProbaActiveRuntime(state.batchMode, featureBufF32);
      state.lastInferenceUs = elapsedUs;
      fruit.probsMap = probsMap;
      fruit.transitLen = fruit.accumulator.transitLen;
      fruit.validSlices = fruit.accumulator.validSlices;
      fruit.scanned = true;
      fruit.scanningNow = false;
      fruit.decision = evaluateSortingDecision(
        state.batchMode,
        probsMap,
        fruit.transitLen,
        fruit.validSlices,
        state.recipe,
        gradeById
      );

      renderDecisionInspector(fruit);
      document.getElementById("inference-timing-chip").textContent =
        `INFERENCE: ${elapsedUs.toFixed(1)} us`;
    }

    function triggerPneumaticActuator(fruit) {
      fruit.actuated = true;
      const dec = fruit.decision;
      state.beltCounters.scanned += 1;
      if (dec.sizeAnomaly) {
        state.beltCounters.anomalies += 1;
      }

      if (dec.action === "keep") {
        state.beltCounters.kept += 1;
        state.nozzleKeepGlow[fruit.laneIdx] = 1.0;
      } else {
        state.beltCounters.ejected += 1;
        state.nozzleFlash[fruit.laneIdx] = 1.0;
        fruit.deflecting = true;

        /* Floating diagnostic reason tag (no cartoon particles) */
        state.floatingBadges.push({
          text: `VLV-0${fruit.laneIdx + 1} | ${dec.reasonBadge}`,
          x: EJECT_X + 16,
          y: fruit.y - 14,
          vx: 28,
          vy: 18,
          life: 1.0,
        });
      }

      updateBeltCountersDom();
      appendActuatorLog(fruit);

      if (state.stepSinglePending) {
        state.stepSinglePending = false;
        state.running = false;
        syncPlayPauseButton();
      }
    }

    function updateBeltCountersDom() {
      const c = state.beltCounters;
      const yieldPct = c.scanned > 0 ? ((c.kept / c.scanned) * 100.0).toFixed(1) : "0.0";
      document.getElementById("belt-total").textContent = String(c.scanned);
      document.getElementById("belt-kept").textContent = String(c.kept);
      document.getElementById("belt-ejected").textContent = String(c.ejected);
      document.getElementById("belt-yield").textContent = `${yieldPct}%`;
      document.getElementById("belt-anomalies").textContent = String(c.anomalies);
    }

    function renderDecisionInspector(fruit) {
      const dec = fruit.decision;
      const badge = document.getElementById("inspector-action-badge");
      if (dec.action === "keep") {
        badge.textContent = "KEEP • CRATE";
        badge.className = "action-pill pill-keep";
      } else {
        badge.textContent = `EJECT • ${dec.reasonBadge}`;
        badge.className = "action-pill pill-eject";
      }

      const ripenessCell =
        dec.ripenessPct !== null
          ? `${dec.ripenessPct.toFixed(1)}% (${dec.ripenessStage})`
          : `${dec.predictedLabel} Cultivar`;

      document.getElementById("inspector-sub").textContent =
        `FRUIT #${fruit.id} • LANE 0${fruit.laneIdx + 1} • ${fruit.sample.campaign_id}`;

      document.getElementById("inspector-body").innerHTML = `
        <div class="insp-top">
          <div class="insp-grade">
            <span class="insp-dot" style="background:${dec.swatchHex};"></span>
            <span>${dec.predictedLabel} (${dec.predictedCode})</span>
          </div>
          <span class="mono-chip">CONF ${(dec.confidence * 100).toFixed(1)}%</span>
        </div>
        <div class="insp-metrics">
          <div class="insp-cell">
            <span>RIPENESS / STAGE</span>
            <strong>${ripenessCell}</strong>
          </div>
          <div class="insp-cell">
            <span>VALID SLICES</span>
            <strong>${fruit.validSlices} / ${fruit.sample.slices.length}</strong>
          </div>
          <div class="insp-cell">
            <span>TRANSIT LEN</span>
            <strong>${fruit.transitLen} steps${dec.sizeAnomaly ? " (!)" : ""}</strong>
          </div>
        </div>
      `;
    }

    function appendActuatorLog(fruit) {
      const dec = fruit.decision;
      const ripenessInfo =
        dec.ripenessPct !== null
          ? `${dec.ripenessPct.toFixed(1)}% / ${(dec.confidence * 100).toFixed(0)}%`
          : `Cultivar / ${(dec.confidence * 100).toFixed(0)}%`;

      state.eventLog.unshift({
        id: fruit.id,
        lane: `L0${fruit.laneIdx + 1}`,
        campaign: fruit.sample.campaign_id,
        trueLabel: fruit.trueSpec ? fruit.trueSpec.color_label : String(fruit.sample.true_grade_id),
        trueHex: fruit.swatchHex,
        predLabel: dec.predictedLabel,
        predHex: dec.swatchHex,
        ripenessInfo,
        kinematics: `${fruit.validSlices} sl / ${fruit.transitLen} st`,
        action: dec.action,
        reasonBadge: dec.action === "keep" ? "KEEP -> CRATE" : `EJECT (${dec.reasonBadge})`,
      });
      if (state.eventLog.length > 10) {
        state.eventLog.length = 10;
      }

      const tbody = document.getElementById("event-log-body");
      tbody.innerHTML = state.eventLog
        .map(
          (ev) => `
          <tr>
            <td>#${ev.id}</td>
            <td>${ev.lane}</td>
            <td>${ev.campaign}</td>
            <td>
              <span class="grade-swatch-dot" style="display:inline-block;vertical-align:middle;margin-right:5px;background:${ev.trueHex};"></span>${ev.trueLabel}
            </td>
            <td>
              <span class="grade-swatch-dot" style="display:inline-block;vertical-align:middle;margin-right:5px;background:${ev.predHex};"></span>${ev.predLabel}
            </td>
            <td>${ev.ripenessInfo}</td>
            <td>${ev.kinematics}</td>
            <td class="${ev.action === "keep" ? "tag-keep" : "tag-eject"}">${ev.reasonBadge}</td>
          </tr>
        `
        )
        .join("");
    }

    function clearBeltForModeSwitch() {
      state.fruits = [];
      state.airPuffs = [];
      state.floatingBadges = [];
      state.spawnCooldown = 0.05;
    }

    function stepSimulation(dtRaw) {
      const dt = Math.min(0.05, dtRaw) * state.speedMultiplier;
      const beltSpeed = BASE_BELT_PX_PER_SEC;

      state.beltOffsetPx = (state.beltOffsetPx + beltSpeed * dt) % 36;
      state.encoderTicks = (state.encoderTicks + Math.max(1, Math.round(beltSpeed * dt * 0.45))) & 0xffff;

      for (let i = 0; i < 3; i++) {
        state.nozzleFlash[i] = Math.max(0, state.nozzleFlash[i] - dt * 2.8);
        state.nozzleKeepGlow[i] = Math.max(0, state.nozzleKeepGlow[i] - dt * 2.2);
      }
      state.cratePulse = Math.max(0, state.cratePulse - dt * 2.5);
      state.chutePulse = Math.max(0, state.chutePulse - dt * 2.5);

      /* Spawn authentic campaign transits onto lanes */
      state.spawnCooldown -= dt;
      if (state.spawnCooldown <= 0) {
        if (spawnFruitOnBelt()) {
          state.spawnCooldown = 0.72;
        } else {
          state.spawnCooldown = 0.2;
        }
      }

      /* Advance fruits across Optical Scan Bar -> Pneumatic Ejector Bank -> Bins */
      const activeFruits = [];
      for (const fruit of state.fruits) {
        if (!fruit.deflecting) {
          fruit.x += beltSpeed * dt;
        } else {
          /* Deflected toward Reject Chute (x: 845..1045, y: 245..345) */
          const targetX = 935;
          const targetY = 305;
          const dx = targetX - fruit.x;
          const dy = targetY - fruit.y;
          const dist = Math.hypot(dx, dy) || 1;
          const ejectSpeed = beltSpeed * 1.55;
          fruit.x += (dx / dist) * ejectSpeed * dt;
          fruit.y += (dy / dist) * ejectSpeed * dt;
        }

        /* Zone 1: Optical Line-Scan Bar frame-by-frame slice streaming */
        const leadEdge = fruit.x + fruit.radius;
        const trailEdge = fruit.x - fruit.radius;
        if (!fruit.scanned && leadEdge >= SCAN_X) {
          fruit.scanningNow = trailEdge <= SCAN_X;
          const totalSlices = fruit.sample.slices.length;
          const progress = Math.max(
            0.0,
            Math.min(1.0, (leadEdge - SCAN_X) / Math.max(1.0, 2.0 * fruit.radius))
          );
          const targetSlices = Math.min(totalSlices, Math.max(1, Math.ceil(progress * totalSlices)));
          while (fruit.slicesFed < targetSlices) {
            const sliceInfo = fruit.accumulator.pushRawRow(fruit.sample.slices[fruit.slicesFed]);
            fruit.slicesFed += 1;
            updateOscilloscope(sliceInfo, fruit.laneIdx);
          }
          if (trailEdge >= SCAN_X) {
            finalizeFruitScan(fruit);
          }
        }

        /* Zone 2: Pneumatic Ejector Bank */
        if (fruit.scanned && !fruit.actuated && fruit.x >= EJECT_X) {
          triggerPneumaticActuator(fruit);
        }

        /* Bin arrival check */
        if (!fruit.deflecting && fruit.x >= 875) {
          /* Smooth glide into Buyer Accepted Crate */
          fruit.y += (124 - fruit.y) * Math.min(1.0, dt * 5.0);
        }
        if (!fruit.deflecting && fruit.x >= 955) {
          state.cratePulse = 1.0;
          continue;
        }
        if (fruit.deflecting && (fruit.x >= 930 || fruit.y >= 298)) {
          state.chutePulse = 1.0;
          continue;
        }

        activeFruits.push(fruit);
      }
      state.fruits = activeFruits;

      /* Advance compressed-air particles */
      state.airPuffs = state.airPuffs.filter((p) => {
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.life -= dt * 2.6;
        return p.life > 0;
      });

      /* Advance floating reason badges */
      state.floatingBadges = state.floatingBadges.filter((b) => {
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.life -= dt * 0.95;
        return b.life > 0;
      });
    }

    /* ---------------- Canvas 3D-Shaded Rendering ---------------- */

    const conveyorCanvas = document.getElementById("conveyor-canvas");
    const cctx = conveyorCanvas.getContext("2d");

    function setupHiDpiCanvas() {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      conveyorCanvas.width = STAGE_W * dpr;
      conveyorCanvas.height = STAGE_H * dpr;
      cctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function shadeHex(hex, factor) {
      const clean = hex.replace("#", "");
      const num = parseInt(clean, 16);
      const r = Math.max(0, Math.min(255, Math.round(((num >> 16) & 0xff) * factor)));
      const g = Math.max(0, Math.min(255, Math.round(((num >> 8) & 0xff) * factor)));
      const b = Math.max(0, Math.min(255, Math.round((num & 0xff) * factor)));
      return `rgb(${r}, ${g}, ${b})`;
    }

    function drawTomato3D(ctx, fruit) {
      const { x, y, radius, swatchHex } = fruit;
      const isDarkGreenMottled = fruit.sample.true_grade_id === 7;

      ctx.save();

      /* Subtle contact shadow */
      ctx.fillStyle = "rgba(0, 0, 0, 0.32)";
      ctx.beginPath();
      ctx.ellipse(x + 1.5, y + 2.5, radius * 1.02, radius * 0.94, 0, 0, Math.PI * 2);
      ctx.fill();

      /* Clean matte industrial specimen contour (no cartoon stem or glare) */
      const grad = ctx.createRadialGradient(
        x - radius * 0.22,
        y - radius * 0.22,
        radius * 0.1,
        x,
        y,
        radius
      );
      grad.addColorStop(0, shadeHex(swatchHex, 1.12));
      grad.addColorStop(0.75, swatchHex);
      grad.addColorStop(1, shadeHex(swatchHex, 0.62));

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.ellipse(x, y, radius * 1.04, radius * 0.92, 0, 0, Math.PI * 2);
      ctx.fill();

      if (isDarkGreenMottled) {
        ctx.strokeStyle = "rgba(167, 243, 208, 0.35)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.ellipse(x, y, radius * 0.66, radius * 0.56, 0.3, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.ellipse(x, y, radius * 1.04, radius * 0.92, 0, 0, Math.PI * 2);
      ctx.stroke();

      /* Precision Machine-Vision ROI Corner Brackets (Cognex/Keyence SCADA style) */
      const boxR = radius + 5;
      const bLen = 5;
      let roiColor = "rgba(148, 163, 184, 0.55)";
      if (fruit.scanningNow) {
        roiColor = "#38bdf8";
      } else if (fruit.scanned && fruit.decision) {
        roiColor = fruit.decision.action === "keep" ? "#22c55e" : "#ef4444";
      }
      ctx.strokeStyle = roiColor;
      ctx.lineWidth = 1.3;
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          const cx = x + sx * boxR;
          const cy = y + sy * boxR;
          ctx.beginPath();
          ctx.moveTo(cx, cy - sy * bLen);
          ctx.lineTo(cx, cy);
          ctx.lineTo(cx - sx * bLen, cy);
          ctx.stroke();
        }
      }

      /* Technical Vision Telemetry Callout */
      ctx.font = "bold 9px ui-monospace, Consolas, monospace";
      let tag = `#${String(fruit.id).padStart(3, "0")}`;
      if (fruit.scanningNow) {
        tag = `S${fruit.slicesFed}/${fruit.sample.slices.length}`;
      } else if (fruit.scanned && fruit.decision) {
        tag =
          fruit.decision.ripenessPct !== null
            ? `${fruit.decision.ripenessPct.toFixed(0)}% ${fruit.decision.action.toUpperCase()}`
            : `${fruit.decision.action.toUpperCase()}`;
      }
      const tw = ctx.measureText(tag).width + 8;
      ctx.fillStyle = "rgba(11, 18, 30, 0.88)";
      ctx.fillRect(x - tw * 0.5, y - boxR - 14, tw, 12);
      ctx.strokeStyle = roiColor;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(x - tw * 0.5, y - boxR - 14, tw, 12);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(tag, x - tw * 0.5 + 4, y - boxR - 5);

      ctx.restore();
    }

    function renderConveyorStage() {
      const ctx = cctx;
      ctx.clearRect(0, 0, STAGE_W, STAGE_H);

      /* Background industrial floorplate */
      ctx.fillStyle = "#070b11";
      ctx.fillRect(0, 0, STAGE_W, STAGE_H);

      /* Top Encoder Telemetry Strip */
      ctx.fillStyle = "#0d1522";
      ctx.fillRect(BELT_LEFT, 10, BELT_RIGHT - BELT_LEFT, 26);
      ctx.strokeStyle = "#1f3047";
      ctx.strokeRect(BELT_LEFT, 10, BELT_RIGHT - BELT_LEFT, 26);
      ctx.font = "bold 10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#8ea2bc";
      const encHex = "0x" + state.encoderTicks.toString(16).toUpperCase().padStart(4, "0");
      ctx.fillText(`ENCODER 16-BIT: ${encHex}`, BELT_LEFT + 10, 27);
      ctx.fillStyle = "#22d3ee";
      ctx.fillText("ZONE 1: 6-BAND VIS/NIR + HSI LINE-SCAN", SCAN_X - 115, 27);
      ctx.fillStyle = "#fbbf24";
      ctx.fillText("ZONE 2: PNEUMATIC EJECTOR BANK", EJECT_X - 96, 27);

      /* 3 Parallel Conveyor Belt Lanes */
      for (let lane = 0; lane < 3; lane++) {
        const cy = LANE_CENTERS_Y[lane];
        const topY = cy - LANE_HEIGHT * 0.5;

        const beltGrad = ctx.createLinearGradient(0, topY, 0, topY + LANE_HEIGHT);
        beltGrad.addColorStop(0, "#101823");
        beltGrad.addColorStop(0.5, "#162232");
        beltGrad.addColorStop(1, "#0f1722");
        ctx.fillStyle = beltGrad;
        ctx.fillRect(BELT_LEFT, topY, BELT_RIGHT - BELT_LEFT, LANE_HEIGHT);

        /* Moving conveyor belt cleats */
        ctx.strokeStyle = "rgba(56, 78, 108, 0.36)";
        ctx.lineWidth = 1.2;
        for (let sx = BELT_LEFT + state.beltOffsetPx; sx < BELT_RIGHT; sx += 36) {
          ctx.beginPath();
          ctx.moveTo(sx, topY + 4);
          ctx.lineTo(sx, topY + LANE_HEIGHT - 4);
          ctx.stroke();
        }

        /* Guide rails */
        ctx.strokeStyle = "#273a54";
        ctx.lineWidth = 2;
        ctx.strokeRect(BELT_LEFT, topY, BELT_RIGHT - BELT_LEFT, LANE_HEIGHT);

        /* Lane badge */
        ctx.fillStyle = "rgba(10, 16, 25, 0.84)";
        ctx.fillRect(BELT_LEFT + 8, topY + 7, 84, 17);
        ctx.font = "bold 10px ui-monospace, Consolas, monospace";
        ctx.fillStyle = "#7dd3fc";
        ctx.fillText(`LANE 0${lane + 1} • CH-${lane}`, BELT_LEFT + 13, topY + 19);
      }

      /* Outfeed guide path to Accepted Crate */
      ctx.strokeStyle = "rgba(34, 197, 94, 0.25)";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      for (let lane = 0; lane < 3; lane++) {
        ctx.beginPath();
        ctx.moveTo(BELT_RIGHT, LANE_CENTERS_Y[lane]);
        ctx.lineTo(842, 126);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      /* Buyer Accepted Crate (Top-Right) */
      const crateX = 842;
      const crateY = 46;
      const crateW = 218;
      const crateH = 152;
      ctx.fillStyle =
        state.cratePulse > 0.05
          ? `rgba(34, 197, 94, ${0.14 + state.cratePulse * 0.16})`
          : "rgba(16, 38, 29, 0.65)";
      ctx.fillRect(crateX, crateY, crateW, crateH);
      ctx.strokeStyle = state.cratePulse > 0.05 ? "#4ade80" : "#236b48";
      ctx.lineWidth = 2;
      ctx.strokeRect(crateX, crateY, crateW, crateH);

      ctx.font = "bold 11px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#4ade80";
      ctx.fillText("BUYER ACCEPTED CRATE", crateX + 14, crateY + 22);
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#9bd6b5";
      ctx.fillText("KEEP -> DIRECT OUTFEED", crateX + 14, crateY + 38);
      ctx.font = "bold 26px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#edf3fb";
      ctx.fillText(String(state.beltCounters.kept), crateX + 14, crateY + 76);

      /* Clean industrial fill-rate bar in Accepted Outfeed */
      const totalOut = Math.max(1, state.beltCounters.scanned);
      const keepRatio = state.beltCounters.kept / totalOut;
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(crateX + 14, crateY + 110, crateW - 28, 12);
      ctx.fillStyle = "#22c55e";
      ctx.fillRect(crateX + 14, crateY + 110, (crateW - 28) * keepRatio, 12);
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`YIELD SHARE: ${(keepRatio * 100).toFixed(1)}%`, crateX + 14, crateY + 138);

      /* Reject Chute (Bottom-Right) */
      const chuteX = 842;
      const chuteY = 214;
      const chuteW = 218;
      const chuteH = 146;
      ctx.fillStyle =
        state.chutePulse > 0.05
          ? `rgba(239, 68, 68, ${0.15 + state.chutePulse * 0.18})`
          : "rgba(42, 17, 22, 0.65)";
      ctx.fillRect(chuteX, chuteY, chuteW, chuteH);
      ctx.strokeStyle = state.chutePulse > 0.05 ? "#f87171" : "#7c2d36";
      ctx.lineWidth = 2;
      ctx.strokeRect(chuteX, chuteY, chuteW, chuteH);

      ctx.font = "bold 11px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#f87171";
      ctx.fillText("REJECT CHUTE", chuteX + 14, chuteY + 22);
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#e2a2a8";
      ctx.fillText("EJECT -> PNEUMATIC DEFLECTION", chuteX + 14, chuteY + 38);
      ctx.font = "bold 26px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#edf3fb";
      ctx.fillText(String(state.beltCounters.ejected), chuteX + 14, chuteY + 76);

      const ejectRatio = state.beltCounters.ejected / Math.max(1, state.beltCounters.scanned);
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(chuteX + 14, chuteY + 106, chuteW - 28, 12);
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(chuteX + 14, chuteY + 106, (chuteW - 28) * ejectRatio, 12);
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`REJECT SHARE: ${(ejectRatio * 100).toFixed(1)}%`, chuteX + 14, chuteY + 134);

      /* Render all tomatoes on the conveyor */
      for (const fruit of state.fruits) {
        drawTomato3D(ctx, fruit);
      }

      /* Zone 1 Overlay: 6-Band VIS/NIR + HSI Optical Line-Scan Bar */
      ctx.fillStyle = "rgba(15, 25, 39, 0.88)";
      ctx.fillRect(SCAN_X - 13, 44, 26, 286);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.4;
      ctx.strokeRect(SCAN_X - 13, 44, 26, 286);

      for (let lane = 0; lane < 3; lane++) {
        const laneScanning = state.fruits.some((f) => f.laneIdx === lane && f.scanningNow);
        const topY = LANE_CENTERS_Y[lane] - LANE_HEIGHT * 0.5;
        if (laneScanning) {
          const glow = ctx.createLinearGradient(SCAN_X - 18, 0, SCAN_X + 18, 0);
          glow.addColorStop(0, "rgba(34, 211, 238, 0)");
          glow.addColorStop(0.5, "rgba(34, 211, 238, 0.48)");
          glow.addColorStop(1, "rgba(34, 211, 238, 0)");
          ctx.fillStyle = glow;
          ctx.fillRect(SCAN_X - 18, topY, 36, LANE_HEIGHT);

          ctx.strokeStyle = "#ff3b5c";
          ctx.lineWidth = 2.4;
        } else {
          ctx.strokeStyle = "rgba(34, 211, 238, 0.42)";
          ctx.lineWidth = 1.2;
        }
        ctx.beginPath();
        ctx.moveTo(SCAN_X, topY + 2);
        ctx.lineTo(SCAN_X, topY + LANE_HEIGHT - 2);
        ctx.stroke();

        /* Sensor LED */
        ctx.fillStyle = laneScanning ? "#22d3ee" : "#1e3a5f";
        ctx.beginPath();
        ctx.arc(SCAN_X, topY + 7, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }

      /* Zone 2 Overlay: Pneumatic Ejector Bank & Nozzles */
      ctx.fillStyle = "rgba(22, 28, 38, 0.9)";
      ctx.fillRect(EJECT_X - 14, 44, 28, 286);
      ctx.strokeStyle = "#4b5e78";
      ctx.lineWidth = 1.3;
      ctx.strokeRect(EJECT_X - 14, 44, 28, 286);

      for (let lane = 0; lane < 3; lane++) {
        const topY = LANE_CENTERS_Y[lane] - LANE_HEIGHT * 0.5;
        const flash = state.nozzleFlash[lane];
        const keepGlow = state.nozzleKeepGlow[lane];

        /* Nozzle body */
        ctx.fillStyle = "#29384d";
        ctx.fillRect(EJECT_X - 10, topY + 2, 20, 14);

        /* Nozzle Status LED */
        if (flash > 0.05) {
          ctx.fillStyle = "#ef4444";
          ctx.shadowColor = "#ef4444";
          ctx.shadowBlur = 14;
        } else if (keepGlow > 0.05) {
          ctx.fillStyle = "#22c55e";
          ctx.shadowColor = "#22c55e";
          ctx.shadowBlur = 10;
        } else {
          ctx.fillStyle = "#475569";
          ctx.shadowBlur = 0;
        }
        ctx.beginPath();
        ctx.arc(EJECT_X, topY + 9, 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;

        /* Technical Solenoid Deflection Vector Indicator */
        if (flash > 0.15) {
          ctx.strokeStyle = `rgba(248, 113, 113, ${0.85 * flash})`;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.moveTo(EJECT_X, topY + 18);
          ctx.lineTo(EJECT_X + 16, topY + 62);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(EJECT_X + 9, topY + 58);
          ctx.lineTo(EJECT_X + 16, topY + 62);
          ctx.lineTo(EJECT_X + 19, topY + 53);
          ctx.stroke();
        }
      }

      /* Floating rejection reason badges */
      ctx.font = "bold 10px ui-monospace, Consolas, monospace";
      for (const b of state.floatingBadges) {
        const alpha = Math.max(0, Math.min(1, b.life * 1.2));
        const textW = ctx.measureText(b.text).width + 14;
        ctx.fillStyle = `rgba(127, 29, 29, ${0.9 * alpha})`;
        ctx.strokeStyle = `rgba(248, 113, 113, ${alpha})`;
        ctx.lineWidth = 1.3;
        ctx.fillRect(b.x, b.y, textW, 19);
        ctx.strokeRect(b.x, b.y, textW, 19);
        ctx.fillStyle = `rgba(254, 226, 226, ${alpha})`;
        ctx.fillText(b.text, b.x + 7, b.y + 13);
      }

      /* Bottom Legend Strip */
      ctx.font = "10px ui-monospace, Consolas, monospace";
      ctx.fillStyle = "#64748b";
      ctx.fillText(
        "REAL FIELD SLICES (17-COL) -> O(1) WELFORD ACCUMULATOR -> FP32 PREORDER FOREST -> DETERMINISTIC PLC EJECT VALVE",
        BELT_LEFT,
        366
      );
    }

    /* ---------------- Event Listeners & Animation Loop ---------------- */

    function syncPlayPauseButton() {
      const btn = document.getElementById("btn-play-pause");
      if (state.running) {
        btn.innerHTML = "&#9208; Pause";
        btn.classList.remove("paused");
      } else {
        btn.innerHTML = "&#9654; Resume";
        btn.classList.add("paused");
      }
    }

    document.getElementById("tab-mode-standard").addEventListener("click", () => {
      if (state.batchMode !== "standard") {
        applyPreset("retail_ready_red_orange");
      }
    });

    document.getElementById("tab-mode-cherry").addEventListener("click", () => {
      if (state.batchMode !== "cherry") {
        applyPreset("cherry_red_yellow_mix");
      }
    });

    document.getElementById("slider-min-pct").addEventListener("input", () => {
      handleRipenessSliderInput("min");
    });

    document.getElementById("slider-max-pct").addEventListener("input", () => {
      handleRipenessSliderInput("max");
    });

    document.getElementById("toggle-size-guard").addEventListener("change", (ev) => {
      state.recipe.ejectOnSizeAnomaly = Boolean(ev.target.checked);
      syncRecipeControlsUi();
    });

    document.getElementById("btn-play-pause").addEventListener("click", () => {
      state.stepSinglePending = false;
      state.running = !state.running;
      syncPlayPauseButton();
    });

    document.getElementById("btn-step-fruit").addEventListener("click", () => {
      const hasUnactuated = state.fruits.some((f) => !f.actuated);
      if (!hasUnactuated) {
        spawnFruitOnBelt(1);
      } else if (state.running) {
        spawnFruitOnBelt();
      }
      if (!state.running) {
        state.stepSinglePending = true;
        state.running = true;
        syncPlayPauseButton();
      }
    });

    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.speedMultiplier = Number(btn.getAttribute("data-speed")) || 1.0;
      });
    });

    document.getElementById("btn-reset-belt").addEventListener("click", () => {
      state.beltCounters = { scanned: 0, kept: 0, ejected: 0, anomalies: 0 };
      state.eventLog = [];
      document.getElementById("event-log-body").innerHTML = "";
      clearBeltForModeSwitch();
      updateBeltCountersDom();
    });

    window.addEventListener("resize", setupHiDpiCanvas);

    /* Initialize subsystems */
    setupHiDpiCanvas();
    initOscilloscopeDom();
    updateHardwareHeaderBadges();
    resolveDossierButton();
    tryLoadOptionalWasmRuntime();
    applyPreset("retail_ready_red_orange");
    spawnFruitOnBelt(0);

    let lastTs = performance.now();
    function frame(now) {
      const dt = (now - lastTs) / 1000.0;
      lastTs = now;
      if (state.running) {
        stepSimulation(dt);
      }
      renderConveyorStage();
      window.requestAnimationFrame(frame);
    }
    window.requestAnimationFrame(frame);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootDigitalTwin);
  } else {
    bootDigitalTwin();
  }
})();
