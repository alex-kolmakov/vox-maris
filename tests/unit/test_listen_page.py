"""The listening page: how sounds are grouped and ordered, what it writes, the local server that
renders clips on demand, and the game rules the page runs."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import psycopg
import pytest

from tests.audio import noise, write
from voxmaris import originals
from voxmaris.tools import listen_page
from voxmaris.tools.listen_page import (
    build_catalogue,
    make_server,
)
from voxmaris.tools.marks import (
    MemoryMarks,
    PostgresMarks,
    clean_mark,
    selection_table,
)

RATE = 8000
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _clip(t0: float, peak: float, lo: float = 200.0, hi: float = 900.0) -> dict[str, Any]:
    return {"t0": t0, "t1": t0 + 2.0, "f_lo": lo, "f_hi": hi, "peak_db": peak}


def _plan() -> dict[str, Any]:
    return {
        "meta": {"place": "a test bay", "date": "1 May 2020", "depth_m": 30.0},
        "found": 7, "capped": True,
        "sections": [{"number": 1, "start_s": 0.0, "end_s": 120.0, "ambience_s": 5.0}],
        "rows": [
            {"screen": "Humpback whale song (probable)", "detail": "3 times", "label": "humpback"},
            {"screen": "Not recognised", "detail": "4 sounds", "label": ""},
        ],
        "segments": [
            {"id": "r1_row", "kind": "row", "row": 0, "examples": [_clip(40.0, 30.0)]},
            {"id": "r2_row", "kind": "row", "row": 1, "examples": [_clip(70.0, 10.0)]},
        ],
    }  # fmt: skip


def _sounds() -> dict[str, Any]:
    return {
        "clear": [
            _clip(40.0, 30.0), _clip(10.0, 40.0), _clip(10.5, 39.0), _clip(80.0, 20.0),
            _clip(100.0, 15.0, 3000.0, 6000.0),
        ],
        "percussive": [_clip(60.0, 5.0, 20.0, 60.0), _clip(61.0, 9.0, 20.0, 60.0)],
    }  # fmt: skip


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    art = run / "artifacts"
    art.mkdir(parents=True)
    write(tmp_path / "rec.wav", noise(120, RATE), RATE)
    (run / "record.json").write_text(json.dumps({"source_path": str(tmp_path / "rec.wav")}))
    (art / "plan.json").write_text(json.dumps(_plan()))
    (art / "soundscape.json").write_text(
        json.dumps({"edges": [10.0, 100.0, 1000.0, 3000.0], "times": [0, 60.0, 120.0],
                    "db": [[1.0, 2.0, 3.0], [2.0, 3.0, 1.0], [3.0, 1.0, 2.0]]})
    )  # fmt: skip
    (art / "sounds.json").write_text(json.dumps(_sounds()))
    (art / "video.mp4").write_bytes(b"not really a video")
    return run


MARK = {"state": "done", "label": "Fish", "certainty": "sure", "flag": "cuts", "note": "grunts"}


def test_the_selection_table_reads_like_a_raven_table() -> None:
    sound = {"begin_s": 5.0, "end_s": 9.5, "low_hz": 254.0, "high_hz": 2324.0, "freq_50": 1523.4,
             "sound_group": "x"}  # fmt: skip
    memory = MemoryMarks()
    memory.save("r", "me", "k1", clean_mark(MARK), sound)
    memory.save(
        "r",
        "me",
        "k2",
        clean_mark({"state": "noise", "note": "a\nb"}),
        {**sound, "begin_s": 1.0, "freq_50": None},
    )
    memory.save("r", "you", "k3", clean_mark({"state": "skip"}), sound)
    lines = selection_table(memory.table("r", "me")).splitlines()
    assert lines[0].split("\t")[:5] == [
        "Selection",
        "View",
        "Channel",
        "Begin Time (s)",
        "End Time (s)",
    ]
    assert lines[1].split("\t")[3:9] == ["1.000", "9.500", "254.0", "2324.0", "", "Not a sound"]
    assert lines[2].split("\t")[3:] == ["5.000", "9.500", "254.0", "2324.0", "1523.4", "Fish", "sure", "cuts the sound", "grunts"]  # fmt: skip
    assert len(memory.load("r", "me")) == 2 and len(memory.load("r", "you")) == 1
    memory.remove("r", "me", "k1")
    memory.remove("r", "me", "never-there")
    assert list(memory.load("r", "me")) == ["k2"]


def test_a_sound_is_found_in_the_original_file_it_came_from() -> None:
    """Joined archive files: a time in the joined audio names the original file, the time in it
    and the clock time, which is what lets anyone check a sound against the archive."""
    assert originals.stamp_of("AMAR509.20190101T005141Z.flac") == "2019-01-01T00:51:41+00:00"
    assert originals.stamp_of("ONMS_PM01_671129638_20221001_002958.flac").startswith(
        "2022-10-01T00:29:58"
    )
    assert originals.stamp_of("FRAM_F5-17_SV1088_20170420-001740.flac").startswith(
        "2017-04-20T00:17:40"
    )
    assert originals.stamp_of("Reef 1.wav") == ""
    found_in = originals.joined([
        ("AMAR509.20190101T001141Z.flac", "https://a/1.flac", 540.0),
        ("AMAR509.20190101T005141Z.flac", "https://a/2.flac", 540.0),
    ])  # fmt: skip
    where = originals.locate(found_in, 600.25)
    assert where == {"file": "AMAR509.20190101T005141Z.flac", "url": "https://a/2.flac",
                     "offset_s": 60.25, "at": "2019-01-01T00:52:41.250000+00:00"}  # fmt: skip
    assert originals.locate(found_in, 0.0)["file"] == "AMAR509.20190101T001141Z.flac"  # type: ignore[index]
    sound = {"begin_s": 600.25, "end_s": 602.0, "low_hz": 20.0, "high_hz": 900.0, "freq_50": None}
    memory = MemoryMarks()
    memory.save("r", "me", "k", clean_mark(MARK), sound)
    head, row = (
        line.split("\t") for line in selection_table(memory.table("r", "me"), found_in).splitlines()
    )
    assert dict(zip(head, row, strict=True))["Begin File"] == "AMAR509.20190101T005141Z.flac"
    assert row[-5:] == [
        "AMAR509.20190101T005141Z.flac",
        "60.250",
        "2019-01-01",
        "00:52:41.250",
        "https://a/2.flac",
    ]


def _call(
    conn: http.client.HTTPConnection, method: str, path: str, body: Any = None
) -> tuple[int, bytes]:
    payload = None if body is None else json.dumps(body)
    conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
    reply = conn.getresponse()
    return reply.status, reply.read()


@needs_ffmpeg
def test_marks_are_saved_through_the_server_and_come_back_by_sound(tmp_path: Path) -> None:
    store = MemoryMarks()
    server = make_server(_run(tmp_path), tmp_path / "live", port=0, store=store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection(
            str(server.server_address[0]), int(server.server_address[1]), timeout=60
        )
        assert _call(conn, "GET", "/api/marks?annotator=ana") == (200, b'{"marks": {}}')
        assert _call(conn, "PUT", "/api/marks/2", {**MARK, "annotator": "ana"})[0] == 204
        assert (
            _call(conn, "PUT", "/api/marks/2", {**MARK, "label": "", "annotator": "ana"})[0] == 400
        )
        assert _call(conn, "PUT", "/api/marks/999", {**MARK})[0] == 404
        assert _call(conn, "PUT", "/api/marks/2", "{not json")[0] == 400
        status, body = _call(conn, "GET", "/api/marks?annotator=ana")
        assert status == 200 and json.loads(body)["marks"]["2"]["label"] == "Fish"
        assert json.loads(_call(conn, "GET", "/api/marks?annotator=bob")[1])["marks"] == {}  # fmt: skip
        status, table = _call(conn, "GET", "/api/selections.txt?annotator=ana")
        assert status == 200 and table.decode().splitlines()[1].split("\t")[8] == "Fish"
        assert _call(conn, "DELETE", "/api/marks/2?annotator=ana")[0] == 204
        assert json.loads(_call(conn, "GET", "/api/marks?annotator=ana")[1])["marks"] == {}  # fmt: skip
        assert _call(conn, "GET", "/api/marks/2")[0] == 404
        assert _call(conn, "GET", "/api/nothing")[0] == 404
        assert _call(conn, "PUT", "/other", {})[0] == 405
        assert _call(conn, "DELETE", "/index.html")[0] == 405
    finally:
        server.shutdown()
        server.server_close()


def _database() -> str | None:
    dsn = os.environ.get("VOXMARIS_MARKS_DSN", listen_page.DEFAULT_DSN)
    try:
        psycopg.connect(dsn, connect_timeout=2).close()
    except psycopg.Error:
        return None
    return dsn


@pytest.mark.skipif(
    _database() is None, reason="needs the marks database (docker compose up -d marks-db)"
)
def test_postgres_keeps_marks_per_person_and_replaces_them_on_change() -> None:
    store = PostgresMarks(_database() or "")
    run = "test-run-" + os.urandom(4).hex()
    sound = {"begin_s": 5.0, "end_s": 9.5, "low_hz": 254.0, "high_hz": 2324.0, "freq_50": 1523.4,
             "sound_group": "g"}  # fmt: skip
    try:
        store.save(run, "ana", "k1", clean_mark(MARK), sound)
        store.save(run, "ana", "k1", clean_mark({**MARK, "label": "Ice"}), sound)  # replaces
        store.save(run, "bob", "k1", clean_mark({"state": "noise"}), {**sound, "freq_50": None})
        assert store.load(run, "ana")["k1"]["label"] == "Ice" and len(store.load(run, "ana")) == 1
        assert store.load(run, "bob")["k1"]["state"] == "noise"
        assert store.table(run, "ana")[0]["begin_s"] == 5.0
        store.remove(run, "ana", "k1")
        assert store.load(run, "ana") == {}
    finally:
        for who in ("ana", "bob"):
            store.remove(run, who, "k1")


def test_calls_come_longest_first_and_keep_their_numbers() -> None:
    """Within a group of calls the longest continuous one comes first (a gap inside a box does not
    count as calling); each sound is numbered by its place in time, whatever the order shown."""

    def call(t0: float, length: float, gap: float = 0.0, peak: float = 30.0) -> dict[str, Any]:
        return {"t0": t0, "t1": t0 + length, "f_lo": 500.0, "f_hi": 900.0, "peak_db": peak,
                "measures": {"duration_90": length, "freq_5": 520.0, "freq_50": 700.0, "freq_95": 880.0},
                "contour": {"gap_s": gap}}  # fmt: skip

    clear = [call(10.0, 1.0, peak=40.0), call(30.0, 3.0), call(50.0, 4.0, gap=2.5), call(70.0, 2.0)]
    groups, items = build_catalogue(
        {"segments": [], "rows": []}, {"clear": clear, "percussive": []}
    )
    assert [g["title"] for g in groups] == ["Mid-pitch calls"]
    assert [i[2] for i in items] == [30.0, 70.0, 50.0, 10.0]  # 3 s, 2 s, 4 s less a 2.5 s gap, 1 s
    assert {i[2]: i[0] for i in items} == {10.0: 1, 30.0: 2, 50.0: 3, 70.0: 4}
