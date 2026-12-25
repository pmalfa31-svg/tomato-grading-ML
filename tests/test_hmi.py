from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tomato_grading.embedded import compile_library, find_compiler, recorded_fruits
from tomato_grading.hmi.server import create_server
from tomato_grading.hmi.session import PITCH, Session

pytestmark = pytest.mark.skipif(find_compiler() is None, reason="no C compiler")


@pytest.fixture
def session(
    root: Path, tmp_path: Path, readings: pd.DataFrame, results: dict[str, Any]
) -> Session:
    library = compile_library(root / "embedded", tmp_path)
    thresholds = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    return Session(library, recorded_fruits(readings), thresholds)


@pytest.fixture
def url(session: Session) -> Iterator[str]:
    server = create_server(session, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def post(url: str, body: Any, content_type: str = "application/json") -> dict[str, Any]:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": content_type}
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def pass_fruits(session: Session, n: int) -> list[dict[str, Any]]:
    """Move the belt by ``n`` fruits and return the state after each of them."""
    return [session.advance(PITCH) for _ in range(n)]


def test_whole_lot(session: Session, readings: pd.DataFrame) -> None:
    states = pass_fruits(session, 138)
    last = [s["last"] for s in states]
    assert [d["number"] for d in last] == list(range(1, 139))
    assert all(d["eject"] == (d["grade"] not in (3, 4)) for d in last)
    kept = sum(not d["eject"] for d in last)
    assert states[-1]["counters"] == {"kept": kept, "ejected": 138 - kept, "missed": 0}
    assert sum(states[-1]["by_grade"]) == 138
    assigned = readings[readings["grade"].notna()].groupby("fruit")["grade"].first()
    assert sorted(d["assigned"] for d in last) == sorted(assigned)


def test_valve_is_open_only_while_an_ejected_fruit_is_in_front_of_it(session: Session) -> None:
    openings = 0
    for _ in range(5 * PITCH):
        state = session.advance(1)
        at_valve = [
            f for f in state["belt"]
            if f["position"] - f["length"] <= state["valve_distance"] <= f["position"]
        ]
        assert state["valve_open"] == any(f["eject"] for f in at_valve)
        openings += state["valve_open"]
    assert openings > 0


def test_a_step_does_not_depend_on_its_size(session: Session) -> None:
    session.advance(150)
    first = session.advance(250)
    assert first["encoder"] == PITCH - 1
    assert first["last"]["number"] == 1


def test_accepted_grades_and_counters(session: Session) -> None:
    session.set_accepted([])
    assert pass_fruits(session, 1)[0]["last"]["eject"]
    session.set_accepted(range(5))
    assert not pass_fruits(session, 1)[0]["last"]["eject"]
    state = session.reset_counters()
    assert state["counters"] == {"kept": 0, "ejected": 0, "missed": 0}
    assert state["accepted"] == [0, 1, 2, 3, 4]
    assert pass_fruits(session, 1)[0]["last"]["number"] == 3


def test_server(url: str) -> None:
    with urllib.request.urlopen(url) as page:
        assert b"<title>Tomato sorter</title>" in page.read()
    assert post(f"{url}/api/accepted", {"grades": [4]})["accepted"] == [4]
    assert post(f"{url}/api/advance", {"counts": 60})["last"]["number"] == 1
    assert post(f"{url}/api/reset", {})["counters"]["ejected"] == 0


@pytest.mark.parametrize(
    ("path", "body", "content_type", "status"),
    [
        ("accepted", {"grades": [7]}, "application/json", 400),
        ("accepted", {}, "application/json", 400),
        ("accepted", [], "application/json", 400),
        ("advance", {"counts": 0}, "application/json", 400),
        ("advance", {"counts": 10**9}, "application/json", 400),
        ("advance", {"counts": 1}, "text/plain", 415),
        ("unknown", {}, "application/json", 404),
    ],
)
def test_server_rejects_bad_requests(
    url: str, path: str, body: Any, content_type: str, status: int
) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        post(f"{url}/api/{path}", body, content_type)
    assert error.value.code == status
