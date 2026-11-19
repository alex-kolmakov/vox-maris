"""The library app: adding recordings by upload and by link, the analysis queue and its progress,
importing finished runs, and the server that ties them to each recording's listening page."""

from __future__ import annotations

import functools
import http.client
import http.server
import io
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.audio import noise, write
from tests.unit.test_listen_page import MARK, RATE, _call, _database, _run, needs_ffmpeg
from voxmaris.app import media
from voxmaris.app.__main__ import main as app_main
from voxmaris.app.catalogue import MemoryCatalogue, PostgresCatalogue, blank
from voxmaris.app.jobs import (
    Jobs,
    _failure,
    _reply_name,
    import_runs,
    new_id,
    progress_from_events,
    run_command,
    safe_name,
)
from voxmaris.app.server import Pages, described, make_app_server
from voxmaris.tools.marks import MemoryMarks

# Stands in for `voxmaris run`: copies a finished run's artifacts, or fails with a message.
FAKE_RUN = """
import json, shutil, sys
from pathlib import Path
fixture, source, run, code = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
if code:
    print("the detector broke")
    sys.exit(code)
shutil.copytree(fixture / "artifacts", run / "artifacts", dirs_exist_ok=True)
(run / "record.json").write_text(json.dumps({"source_path": source}))
(run / "events.jsonl").write_text(json.dumps({"kind": "run", "phase": "start", "session_id": "s"}))
(run / "summary.json").write_text(
    json.dumps({"status": "completed", "sounds_clear": 5, "sounds_percussive": 2}))
"""


def _fake(fixture: Path, code: int = 0) -> Callable[[dict[str, Any], Path, Path], list[str]]:
    def command(rec: dict[str, Any], meta: Path, runs: Path) -> list[str]:
        return [sys.executable, "-c", FAKE_RUN, str(fixture), rec["file_path"],
                str(runs / rec["id"]), str(code)]  # fmt: skip

    return command


def _events(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    return path


def test_progress_follows_the_latest_session_of_the_event_log(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    assert progress_from_events(log, 4, True) is None
    old = [{"kind": "run", "phase": "start", "session_id": "a"},
           {"kind": "step", "name": "render", "phase": "start", "session_id": "a"}]  # fmt: skip
    new = [{"kind": "run", "phase": "start", "session_id": "b"},
           {"kind": "step", "name": "inspect", "phase": "start", "session_id": "b"}]  # fmt: skip
    assert progress_from_events(_events(log, old + new), 4, True) == ("Checking the file", 0.0)
    chunks = [{"kind": "step", "name": "measure_chunks", "phase": "start", "session_id": "b"}] + [
        {"kind": "tool", "name": "find_sounds", "phase": "end", "session_id": "b"}
    ] * 2  # fmt: skip
    stage, share = progress_from_events(_events(log, old + new + chunks), 4, True) or ("", 0)
    assert stage == "Finding sounds: part 3 of 4" and share == pytest.approx(0.04 + 0.66 / 2)
    narrate = [{"kind": "step", "name": "narrate", "phase": "start", "session_id": "b"}]
    assert progress_from_events(_events(log, new + chunks + narrate), 4, True) == (
        "Writing and narrating the teaser", 0.78)  # fmt: skip
    # without a video the run ends after recognising its sources
    assert progress_from_events(_events(log, new + narrate), 4, False) == (
        "Recognising what made them", 0.9)  # fmt: skip
    assert progress_from_events(_events(log, [{"kind": "step"}]), 4, True) is None


def test_names_and_ids_are_safe_and_unique() -> None:
    assert safe_name("../../etc/pass wd.wav") == "pass_wd.wav"
    assert safe_name("C:\\rec\\a.flac") == "a.flac" and safe_name("...", "x.wav") == "x.wav"
    assert new_id("NRS01 2016 (joined).flac", []) == "nrs01-2016-joined"
    assert new_id("a.wav", ["a", "a-2"]) == "a-3" and new_id("###.wav", []) == "recording"
    assert _reply_name('attachment; filename="My Reef.flac"', "https://x/y") == "My_Reef.flac"
    assert _reply_name("", "https://x/data/clip%201.wav?dl=1") == "clip_1.wav"
    assert _reply_name("", "https://x/download") == "download.wav"


def test_what_a_person_types_is_checked_and_cleaned() -> None:
    fields = described({"place": "  Reef ", "lat": "20.5", "lon": "", "note": "x" * 3000})
    assert fields["place"] == "Reef" and fields["lat"] == 20.5 and fields["lon"] is None
    assert len(fields["note"]) == 2000 and fields["station"] == ""
    for bad in ({"place": ""}, {"place": "a", "lat": "north"}, {"place": "a", "lat": 91},
                {"place": "a", "lon": -181}):  # fmt: skip
        with pytest.raises(ValueError):
            described(bad)


def test_the_run_command_is_the_one_a_person_would_type(tmp_path: Path) -> None:
    rec = blank("reef", file_path="/r/reef.wav", place="", make_video=False)
    cmd = run_command(rec, tmp_path / "meta.json", tmp_path / "runs")
    assert cmd[1:5] == ["-m", "voxmaris", "run", "/r/reef.wav"] and "--video" not in cmd
    assert cmd[cmd.index("--title") + 1] == "reef"
    assert run_command({**rec, "make_video": True}, tmp_path, tmp_path)[-1] == "--video"


def test_a_failed_run_says_why_in_words(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    assert "exit code 3" in _failure(3, tmp_path, log)
    log.write_text("starting\ncommit your changes before making a video:\n M x.py\n")
    assert "committed" in _failure(2, tmp_path, log)
    (tmp_path / "summary.json").write_text(json.dumps({"status": "rejected", "reason": "silent"}))
    assert "silent" in _failure(1, tmp_path, log)
    (tmp_path / "summary.json").write_text(json.dumps({"status": "needs_triage", "reason": "x"}))
    assert "difficult" in _failure(1, tmp_path, log)


def test_the_memory_catalogue_keeps_rows_apart() -> None:
    cat = MemoryCatalogue({"a": 3})
    cat.add(blank("a", place="Reef"))
    with pytest.raises(KeyError):
        cat.add(blank("a"))
    with pytest.raises(ValueError, match="unknown"):
        blank("b", colour="red")
    cat.update("a", status="ready")
    cat.update("missing", status="ready")
    assert cat.get("a")["status"] == "ready" and cat.get("b") is None  # type: ignore[index]
    assert cat.marked() == {"a": 3} and [r["id"] for r in cat.all()] == ["a"]
    cat.remove("a")
    assert cat.all() == []


@pytest.mark.skipif(_database() is None, reason="needs the database (docker compose up -d)")
def test_postgres_keeps_the_library() -> None:
    cat = PostgresCatalogue(_database() or "")
    rec_id = "test-" + os.urandom(4).hex()
    try:
        cat.add(blank(rec_id, place="Reef", named=["Fish"], lat=1.5))
        with pytest.raises(KeyError):
            cat.add(blank(rec_id))
        cat.update(rec_id, status="ready", groups=[{"title": "g", "total": 2}])
        cat.update(rec_id)
        with pytest.raises(ValueError, match="unknown"):
            cat.update(rec_id, colour="red")
        row = cat.get(rec_id) or {}
        assert row["status"] == "ready" and row["named"] == ["Fish"] and row["lat"] == 1.5
        assert row["groups"][0]["total"] == 2 and any(r["id"] == rec_id for r in cat.all())
        assert isinstance(cat.marked(), dict)
    finally:
        cat.remove(rec_id)
    assert cat.get(rec_id) is None


def _finished(runs: Path, name: str, video: bool = True) -> Path:
    """A finished run of its own recording, in `runs`."""
    tmp = runs.parent / f"src-{name}"
    tmp.mkdir(parents=True)
    run = _run(tmp).rename(runs / name) if runs.is_dir() else None
    if run is None:
        runs.mkdir(parents=True)
        run = _run(tmp).rename(runs / name)
    if not video:
        (run / "artifacts" / "video.mp4").unlink()
    (run / "summary.json").write_text(json.dumps({"status": "completed", "sounds_clear": 5}))
    return run


def test_finished_runs_come_in_once_per_recording_preferring_one_with_a_video(
    tmp_path: Path,
) -> None:
    runs, files = tmp_path / "runs", tmp_path / "files"
    first = _finished(runs, "reef-a")
    other = _finished(runs, "reef-b", video=False)
    (other / "record.json").write_text((first / "record.json").read_text())  # same recording
    os.utime(other / "summary.json", (time.time() + 60, time.time() + 60))  # newer, no video
    _finished(runs, "bay")
    gone = _finished(runs, "gone")
    (gone / "record.json").write_text(json.dumps({"source_path": str(tmp_path / "nowhere.wav")}))
    (runs / "notes").mkdir()
    cat = MemoryCatalogue()
    assert import_runs(cat, runs, files) == ["bay", "reef-a"]
    row = cat.get("reef-a") or {}
    assert row["status"] == "ready" and row["place"] == "a test bay" and row["sounds"] == 5
    assert row["video"] is True and row["duration_s"] == 120.0 and row["lat"] is None
    assert (files / "reef-a" / "cover.jpg").is_file()
    assert import_runs(cat, runs, files) == []  # already there
    assert import_runs(cat, tmp_path / "none", files) == []


def test_the_map_is_cut_once_from_the_relief_when_there_is_one(tmp_path: Path) -> None:
    out = tmp_path / "relief.jpg"
    assert media.relief(tmp_path, out) is False
    np.save(tmp_path / "NE1_50M_SR_W.npy", np.zeros((180, 360, 3), np.uint8))
    assert media.relief(tmp_path, out) is True and out.is_file()
    assert media.relief(tmp_path / "elsewhere", out) is True  # already made


class _App:
    def __init__(self, tmp_path: Path, code: int = 0) -> None:
        self.files, self.runs = tmp_path / "files", tmp_path / "runs"
        self.files.mkdir()
        self.runs.mkdir()
        fixture_home = tmp_path / "fixture"
        fixture_home.mkdir()
        self.fixture = _run(fixture_home)
        self.catalogue, self.marks = MemoryCatalogue(), MemoryMarks()
        self.pages = Pages(self.runs, self.files)
        self.jobs = Jobs(self.catalogue, self.files, self.runs, command=_fake(self.fixture, code),
                         open_page=self.pages.open, poll_s=0.05)  # fmt: skip
        self.wav = write(tmp_path / "upload.wav", noise(120, RATE), RATE)

    def serve(self) -> http.client.HTTPConnection:
        self.jobs.start()
        self.server = make_app_server(self.catalogue, self.marks, self.jobs, self.pages, port=0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        host, port = self.server.server_address[0], self.server.server_address[1]
        return http.client.HTTPConnection(str(host), int(port), timeout=60)

    def wait(self, rec_id: str, *statuses: str) -> dict[str, Any]:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            rec = self.catalogue.get(rec_id) or {}
            if rec.get("status") in statuses:
                return rec
            time.sleep(0.05)
        raise AssertionError(f"{rec_id} is {self.catalogue.get(rec_id)}")


@pytest.fixture
def app(tmp_path: Path) -> Iterator[tuple[_App, http.client.HTTPConnection]]:
    made = _App(tmp_path)
    conn = made.serve()
    try:
        yield made, conn
    finally:
        made.server.shutdown()
        made.server.server_close()


def _put_file(conn: http.client.HTTPConnection, rec_id: str, data: bytes) -> int:
    conn.request("PUT", f"/api/recordings/{rec_id}/file", body=data)
    reply = conn.getresponse()
    reply.read()
    return reply.status


@needs_ffmpeg
def test_an_upload_is_analysed_and_opens_as_a_listening_page_with_marks(
    app: tuple[_App, http.client.HTTPConnection],
) -> None:
    made, conn = app
    status, page = _call(conn, "GET", "/")
    assert status == 200 and b"The library" in page
    body = {"place": "Palancar reef", "lat": 20.3, "lon": -87.0, "file_name": "Reef 1.wav",
            "make_video": False}  # fmt: skip
    status, reply = _call(conn, "POST", "/api/recordings", body)
    rec = json.loads(reply)
    assert status == 201 and rec["id"] == "reef-1" and rec["status"] == "uploading"
    assert "file_path" not in rec
    assert _put_file(conn, "reef-1", made.wav.read_bytes()) == 200
    ready = made.wait("reef-1", "ready", "failed")
    assert ready["status"] == "ready", ready["error"]
    assert ready["place"] == "Palancar reef" and ready["sounds"] == 7 and ready["video"] is True
    assert (
        ready["duration_s"] == 120.0
        and ready["groups"]
        and (made.files / "reef-1/meta.json").is_file()
    )
    meta = json.loads((made.files / "reef-1/meta.json").read_text())
    assert meta["place"] == "Palancar reef" and meta["lat"] == 20.3
    listing = json.loads(_call(conn, "GET", "/api/recordings")[1])
    assert [r["id"] for r in listing["recordings"]] == ["reef-1"] and listing["map"] is None
    assert _call(conn, "GET", "/media/reef-1/cover.jpg")[1][:2] == b"\xff\xd8"
    assert _call(conn, "GET", "/media/relief.jpg")[0] == 404
    conn.request("GET", "/r/reef-1")
    moved = conn.getresponse()
    moved.read()
    assert moved.status == 301 and moved.getheader("Location") == "/r/reef-1/"
    status, page = _call(conn, "GET", "/r/reef-1/")
    assert status == 200 and b'href="/">Library' in page and b"Download the teaser" in page
    assert _call(conn, "GET", "/r/reef-1/clips/7.jpg")[1][:2] == b"\xff\xd8"
    assert _call(conn, "PUT", "/r/reef-1/api/marks/2", {**MARK, "annotator": "ana"})[0] == 204
    assert list(made.marks.load("reef-1", "ana"))  # stored under the recording's id
    marks = json.loads(_call(conn, "GET", "/r/reef-1/api/marks?annotator=ana")[1])["marks"]
    assert marks["2"]["label"] == "Fish"
    assert _call(conn, "DELETE", "/r/reef-1/api/marks/2?annotator=ana")[0] == 204
    assert _call(conn, "POST", "/api/recordings/reef-1/analyse")[0] == 409  # already done
    assert _call(conn, "DELETE", "/api/recordings/reef-1")[0] == 204
    assert not (made.files / "reef-1").exists() and not (made.runs / "reef-1").exists()
    assert _call(conn, "GET", "/r/reef-1/")[0] == 404


@needs_ffmpeg
def test_a_link_is_downloaded_then_analysed(
    app: tuple[_App, http.client.HTTPConnection], tmp_path: Path
) -> None:
    made, conn = app
    www = tmp_path / "www"
    www.mkdir()
    made.wav.rename(www / "bay.flac.wav")
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    site = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(quiet, directory=str(www))
    )
    threading.Thread(target=site.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{site.server_address[1]}"
    try:
        status, reply = _call(conn, "POST", "/api/recordings",
                              {"place": "Bay", "source_url": f"{base}/bay.flac.wav"})  # fmt: skip
        assert status == 201 and json.loads(reply)["id"] == "bay-flac"
        ready = made.wait("bay-flac", "ready", "failed")
        assert ready["status"] == "ready" and ready["file_name"] == "bay.flac.wav"
        _call(conn, "POST", "/api/recordings", {"place": "Gone", "source_url": f"{base}/no.wav"})
        failed = made.wait("no", "failed")
        assert failed["error"].startswith("The download failed")
        (www / "junk.wav").write_text("not audio")
        _call(conn, "POST", "/api/recordings",
              {"place": "Junk", "source_url": f"{base}/junk.wav", "analyse": False})  # fmt: skip
        assert "WAV or FLAC" in made.wait("junk", "failed")["error"]
        # a failed download can be tried again; it fails the same way
        assert _call(conn, "POST", "/api/recordings/no/analyse")[0] == 202
        made.wait("no", "failed")
    finally:
        site.shutdown()
        site.server_close()


def test_kept_for_later_waits_until_asked_and_bad_requests_are_refused(
    app: tuple[_App, http.client.HTTPConnection],
) -> None:
    made, conn = app
    later = {"place": "Harbour", "file_name": "harbour.flac", "analyse": False}
    rec_id = json.loads(_call(conn, "POST", "/api/recordings", later)[1])["id"]
    assert _put_file(conn, rec_id, made.wav.read_bytes()) == 200
    assert made.wait(rec_id, "waiting")["sample_rate"] == RATE
    assert _call(conn, "PUT", f"/api/recordings/{rec_id}/file", {})[0] == 409  # already in
    for body in ({"place": "", "file_name": "a.wav"}, {"place": "a", "file_name": "a.mp3"},
                 {"place": "a", "source_url": "ftp://x/a.wav"}, "{oops"):  # fmt: skip
        assert _call(conn, "POST", "/api/recordings", body)[0] == 400, body
    assert _call(conn, "GET", "/api/recordings/nope")[0] == 404
    assert _call(conn, "GET", f"/api/recordings/{rec_id}")[0] == 200
    assert _call(conn, "PUT", f"/api/recordings/{rec_id}")[0] == 405
    assert _call(conn, "DELETE", "/api/recordings")[0] == 405
    for path in ("/elsewhere", "/r/nope/", f"/r/{rec_id}/", "/api/marks"):
        assert _call(conn, "GET", path)[0] == 404, path
    assert _call(conn, "POST", "/elsewhere")[0] == 404
    assert _call(conn, "PUT", "/api/marks/1", MARK)[0] == 404
    assert _call(conn, "DELETE", "/api/marks/1")[0] == 404


def test_a_failed_analysis_says_why_and_can_be_retried(tmp_path: Path) -> None:
    made = _App(tmp_path, code=1)
    conn = made.serve()
    try:
        rec_id = json.loads(_call(conn, "POST", "/api/recordings",
                                  {"place": "Reef", "file_name": "r.wav"})[1])["id"]  # fmt: skip
        assert _put_file(conn, rec_id, made.wav.read_bytes()) == 200
        failed = made.wait(rec_id, "failed")
        assert failed["error"] == "The analysis stopped: the detector broke"
        made.jobs.command = _fake(made.fixture)
        assert _call(conn, "POST", f"/api/recordings/{rec_id}/analyse")[0] == 202
        assert made.wait(rec_id, "ready", "failed")["status"] == "ready"
    finally:
        made.server.shutdown()
        made.server.server_close()


def test_an_upload_cut_short_fails_and_a_missing_file_cannot_be_retried(tmp_path: Path) -> None:
    made = _App(tmp_path)
    made.catalogue.add(blank("cut", place="Reef", file_name="cut.wav", status="uploading"))
    made.jobs.receive("cut", io.BytesIO(b"RIFF"), 1000, analyse=True)
    assert "cut short" in (made.catalogue.get("cut") or {})["error"]
    with pytest.raises(KeyError):
        made.jobs.receive("nobody", io.BytesIO(b""), 0, analyse=True)
    conn = made.serve()
    try:
        assert _call(conn, "POST", "/api/recordings/cut/analyse")[0] == 409
    finally:
        made.server.shutdown()
        made.server.server_close()


def test_a_restart_picks_up_where_the_last_session_left_off(tmp_path: Path) -> None:
    made = _App(tmp_path)
    made.catalogue.add(blank("up", place="a", status="uploading"))
    made.catalogue.add(
        blank("dl", place="b", status="downloading", source_url="http://127.0.0.1:9/x.wav")
    )
    made.catalogue.add(blank("mid", place="c", status="analysing", file_path=str(made.wav),
                             duration_s=120.0, make_video=False))  # fmt: skip
    made.jobs.start()
    assert "interrupted" in made.wait("up", "failed")["error"]
    assert made.wait("dl", "failed")["error"].startswith("The download failed")
    assert made.wait("mid", "ready", "failed")["status"] == "ready"


def test_the_app_refuses_to_start_without_its_database(
    capsys: pytest.CaptureFixture[str],
) -> None:
    dsn = "postgresql://nobody:x@127.0.0.1:1/none"  # pragma: allowlist secret
    assert app_main(["--dsn", dsn]) == 1
    assert "docker compose up -d marks-db" in capsys.readouterr().err
