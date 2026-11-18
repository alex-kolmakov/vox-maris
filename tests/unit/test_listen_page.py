"""The listening page: how sounds are grouped and ordered, what it writes, the local server that
renders clips on demand, and the game rules the page runs."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import matplotlib.pyplot as plt
import psycopg
import pytest
from matplotlib.patches import Rectangle

from tests.audio import noise, write
from voxmaris.tools import listen_page
from voxmaris.tools.listen_page import (
    best_first,
    build_catalogue,
    build_page,
    make_server,
    open_store,
)
from voxmaris.tools.marks import (
    MemoryMarks,
    PostgresMarks,
    annotator_name,
    clean_mark,
    selection_table,
    sound_key,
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


def test_the_best_of_a_group_come_first_and_near_repeats_wait() -> None:
    rows = [_clip(10.0, 40.0), _clip(10.5, 39.0), _clip(80.0, 20.0), _clip(30.0, 25.0)]
    assert [r["t0"] for r in best_first(rows)] == [10.0, 30.0, 80.0, 10.5]


def test_sounds_are_grouped_by_what_was_named_then_by_type_and_pitch() -> None:
    groups, items = build_catalogue(_plan(), _sounds())
    titles = [g["title"] for g in groups]
    assert titles == [
        "Humpback whale song (probable)", "Mid-pitch calls", "High whistles and chirps",
        "Short bursts, low pitch",
    ]  # fmt: skip
    assert [g["total"] for g in groups] == [1, 3, 1, 2]  # the named example is not counted twice
    assert [i[0] for i in items] == list(range(1, 8)) and items[0][2] == 40.0
    mid = [i for i in items if i[1] == 1]
    assert [i[2] for i in mid] == [10.0, 80.0, 10.5]  # best first, the near-repeat last


def test_pitch_group_follows_the_measured_median_not_the_box_edges() -> None:
    # A box from 200 to 3000 Hz centres on 775 Hz (mid) but this sound's energy sits at 120 Hz.
    low = {
        **_clip(10.0, 30.0, 200.0, 3000.0),
        "measures": {"freq_5": 90, "freq_50": 120, "freq_95": 400},
    }
    plain = _clip(20.0, 20.0, 200.0, 3000.0)  # never measured: the box centre is all there is
    plan = {**_plan(), "rows": [], "segments": []}
    groups, items = build_catalogue(plan, {"clear": [low, plain], "percussive": []})
    assert [g["title"] for g in groups] == ["Low calls and rumbles", "Mid-pitch calls"]
    assert items[0][6:] == [90, 120, 400] and items[1][6:] == [None, None, None]


def test_the_picture_draws_the_detectors_box_where_the_sound_is() -> None:
    reader = SimpleNamespace(top=3800.0)
    _, ax = plt.subplots()
    listen_page._draw_box(ax, reader, {"t0": 50.0, "t1": 54.0, "f_lo": 200.0, "f_hi": 9000.0})  # type: ignore[arg-type]
    box = cast(Rectangle, ax.patches[0])
    # one second of padding before the sound, and the top edge held at what the recording holds
    assert (box.get_x(), box.get_width()) == (1.0, 4.0)
    assert (box.get_y(), box.get_height()) == (200.0, 3600.0)
    plt.close("all")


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


@needs_ffmpeg
def test_a_shared_folder_holds_the_best_of_each_group_and_says_it_is_partial(
    tmp_path: Path,
) -> None:
    page = build_page(_run(tmp_path), tmp_path / "out", per_group=1)
    out = tmp_path / "out"
    data = json.loads((out / "data.js").read_text().removeprefix("const DATA = ").rstrip(";\n"))
    assert page.name == "index.html" and data["total"] == 7 and data["partial"] is True
    assert len(data["sounds"]) == 4 and data["capped"] is True  # one per group
    assert "a test bay" in page.read_text() and "1 May 2020" in page.read_text()
    assert "at least 7" in page.read_text() and "{{" not in page.read_text()
    assert "Keyboard shortcuts" in page.read_text() and "How this works" in page.read_text()
    assert (out / "game.js").is_file() and (out / "overview.png").is_file()
    assert (out / "video.mp4").is_file()
    clips = sorted(p.name for p in (out / "clips").iterdir())
    assert len(clips) == 8 and "1.jpg" in clips and "1.m4a" in clips


@needs_ffmpeg
def test_the_server_offers_every_sound_and_renders_a_clip_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(listen_page, "FIRST_DECK", 1)  # only the best of each group at start
    server = make_server(_run(tmp_path), tmp_path / "live", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[0], server.server_address[1]
        data = (tmp_path / "live/data.js").read_text()
        assert '"partial": false' in data and len(json.loads(
            data.removeprefix("const DATA = ").rstrip(";\n"))["sounds"]) == 7  # fmt: skip
        # the seventh sound is not among the first of its group, so it is not rendered yet
        assert not (tmp_path / "live/clips/7.jpg").exists()
        conn = http.client.HTTPConnection(str(host), int(port), timeout=60)
        conn.request("GET", "/clips/7.jpg")
        reply = conn.getresponse()
        assert reply.status == 200 and reply.read()[:2] == b"\xff\xd8"
        conn.request("GET", "/clips/99.jpg")
        missing = conn.getresponse()
        missing.read()
        assert missing.status == 404
        conn.request("GET", "/clips/../index.html")
        assert conn.getresponse().status in (200, 301, 404)
    finally:
        server.shutdown()
        server.server_close()


def test_the_command_line_validates_its_mode() -> None:
    with pytest.raises(SystemExit):
        listen_page.main(["nonsense", "a", "b"])


GAME_CHECK = """
const g = require(process.argv[1]);
const ids = ["1", "2", "3", "4", "5", "6"];
const m = {1: {state: "done", label: "Fish"}, 2: {state: "skip"}, 3: {state: "done", label: "Ice"}};
const after = {...m, 4: {state: "done", label: "Whale"}};
const big = Object.fromEntries([...Array(199).keys()].map(i => [i, {state: "done"}]));
console.log(JSON.stringify({
  can: [g.canIdentify("", ""), g.canIdentify("Whale", ""), g.canIdentify("Other", " "),
        g.canIdentify("Other", "clicks")],
  deck: g.deck(ids, m, 2), deckAfter: g.deck(ids, after, 2), deckEnd: g.deck(["1", "2"], m),
  counts: g.counts(ids, m), none: g.finished(ids, m), allSkipped: g.finished(["2"], m),
  doneAll: g.finished(["1"], m), noIds: g.finished([], {}),
  share: [g.share(0, 100).text, g.share(1, 14427).text, g.share(1, 100).text, g.share(5, 100).text,
          g.share(55, 100).text, g.share(99, 100).text, g.share(100, 100).text, g.share(1, 1e6).text],
  almost: g.share(199, 200).text,
  noise: [g.share(3, 5, 2).text, g.share(0, 5, 5).text, g.share(1, 1, 0).text],
  withNoise: g.counts(["1", "2"], {1: {state: "noise"}}), finishedNoise: g.finished(["1"], {1: {state: "noise"}}),
  levels: [0, 4, 5, 15, 40, 100].map(g.level), next: g.nextLevel(3), top: g.nextLevel(100),
  csv: g.csvRow(['a"b', 3]), state: [g.state(undefined), g.state({state: "skip"}), g.state({})],
}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_game_rules_queue_the_next_best_and_reach_100_only_when_all_are_done() -> None:
    rules = Path(listen_page.__file__).parent.parent / "listen_page.js"
    done = subprocess.run(
        [shutil.which("node") or "node", "-e", GAME_CHECK, str(rules)],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    out = json.loads(done.stdout)
    assert out["can"] == [False, True, False, True]  # Other needs a few words
    assert out["deck"] == ["4", "5"]  # identified and skipped sounds leave the queue
    assert out["deckAfter"] == ["5", "6"]  # identifying one brings in the next best
    assert out["deckEnd"] == [] and out["counts"] == {"done": 2, "skip": 1, "noise": 0, "open": 3}
    assert out["none"] == {"open": 3, "skipped": 1, "noise": 0, "none_left": False}
    assert out["allSkipped"]["none_left"] is True and out["allSkipped"]["skipped"] == 1
    assert out["doneAll"]["none_left"] is True and out["noIds"]["none_left"] is False
    assert out["share"] == ["0%", "<0.01%", "1.0%", "5.0%", "55%", "99%", "100%", "<0.01%"]
    assert out["almost"] == "99%"  # 100 is only for every single sound
    assert out["noise"] == ["100%", "0%", "100%"]  # boxes with no sound leave the total
    assert out["withNoise"] == {"done": 0, "skip": 0, "noise": 1, "open": 1}
    assert out["finishedNoise"]["none_left"] is True and out["finishedNoise"]["noise"] == 1
    assert out["levels"][0] == "Just listening" and out["levels"][-1] == "Soundscape mapper"
    assert out["levels"][2] == "Ear in the water" and out["levels"][3] == "Hydrophone hand"
    assert out["next"] == {"name": "Ear in the water", "at": 5} and out["top"] is None
    assert out["csv"] == '"a""b","3"' and out["state"] == ["open", "skip", "open"]


MARK = {"state": "done", "label": "Fish", "certainty": "sure", "flag": "cuts", "note": "grunts"}


def test_a_mark_keeps_known_values_and_other_needs_words() -> None:
    assert clean_mark({**MARK, "label": " Fish "})["label"] == "Fish"
    assert clean_mark({"state": "noise"})["state"] == "noise"
    for bad in (
        {**MARK, "state": "maybe"}, {**MARK, "certainty": "very"}, {**MARK, "flag": "odd"},
        {**MARK, "label": ""}, {**MARK, "label": "Other", "note": " "},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            clean_mark(bad)
    assert annotator_name("  Ana   Maria ") == "Ana Maria" and annotator_name("") == "me"
    assert len(annotator_name("x" * 99)) == 40
    assert sound_key(10.0, 12.345, 253.9, 2324.2) == "10.00_12.35_254_2324"  # fmt: skip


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


@needs_ffmpeg
def test_without_a_database_the_api_says_so_and_the_page_keeps_marks_in_the_browser(
    tmp_path: Path,
) -> None:
    server = make_server(_run(tmp_path), tmp_path / "live", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection(
            str(server.server_address[0]), int(server.server_address[1]), timeout=60
        )
        assert _call(conn, "GET", "/api/marks")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_an_unreachable_database_is_reported_and_off_skips_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert open_store("off") is None
    assert open_store("postgresql://nobody:x@127.0.0.1:1/none") is None  # pragma: allowlist secret
    assert "marks stay in the browser" in capsys.readouterr().err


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
