"""The library app: the jobs (download, analyse, import), how they are dispatched, and the web app
that adds recordings, hands their work to the jobs and serves each listening page with its marks.

The database is SQLite in a temporary folder and `voxmaris run` is a stand-in script, so these
run without Docker and in seconds; the Postgres test runs when the database is up."""

from __future__ import annotations

import dataclasses
import functools
import http.server
import json
import os
import socket
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from moto.server import ThreadedMotoServer
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from tests.audio import noise, write
from tests.unit.test_listen_page import MARK, RATE, _database, _run, needs_ffmpeg
from voxmaris.app import job, media, settings, tasks
from voxmaris.app.db import Base, Recording, Status, connect, update
from voxmaris.app.dispatch import CeleryDispatch, InlineDispatch, Job, make_celery
from voxmaris.app.jobs import (
    JOBS,
    Context,
    TooLarge,
    UnsafeLink,
    _reply_name,
    analyse,
    check_link,
    clips,
    failure,
    fetch,
    import_runs,
    new_id,
    progress_from_events,
    run_command,
    safe_name,
    save_stream,
    video_problem,
    want_clips,
)
from voxmaris.app.migrate import FIRST, _config, upgrade
from voxmaris.app.migrate import main as migrate_main
from voxmaris.app.settings import Settings
from voxmaris.app.storage import Bucket, Storage
from voxmaris.app.web import create_app
from voxmaris.errors import PermanentError
from voxmaris.tools.listen_page import prepare_live, render_ahead
from voxmaris.tools.marks import MemoryMarks, PostgresMarks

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
(run / "summary.json").write_text(json.dumps({"status": "completed", "sounds_clear": 5,
    "sounds_percussive": 2, "video_error": "narration failed:\\n  ...\\nNo module named x"}))
"""


def _settings(tmp_path: Path, s3: str = "http://127.0.0.1:1", **values: Any) -> Settings:
    bucket = Bucket(endpoint=s3, public="", name=f"t{uuid.uuid4().hex[:12]}", key="test",
                    secret="test")  # noqa: S106  # pragma: allowlist secret (test server)  # fmt: skip
    return Settings(
        database=f"sqlite:///{tmp_path / 'library.db'}", broker="memory://",
        files=tmp_path / "files", runs=tmp_path / "runs", maps=tmp_path / "maps", bucket=bucket,
        hosts=("testserver",), **values,
    )  # fmt: skip


@pytest.fixture(scope="session")
def s3() -> Iterator[str]:
    """A real S3 API (moto) on this machine, for the whole test run; each test has its own
    bucket."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=port, verbose=False)
    server.start()
    yield f"http://127.0.0.1:{port}"
    server.stop()


def _keys(storage: Storage, prefix: str) -> list[str]:
    found = storage.client.list_objects_v2(Bucket=storage.bucket, Prefix=prefix)
    return sorted(o["Key"] for o in found.get("Contents", []) if "Key" in o)


class _Reply(Protocol):
    """What a test needs of a response, whichever HTTP library the test client uses."""

    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    @property
    def headers(self) -> Mapping[str, str]: ...


def _follow(reply: _Reply) -> httpx.Response:
    """Where the app sent the browser: the signed link to the bucket."""
    assert reply.status_code == 307, reply.text
    return httpx.get(reply.headers["location"])


def _events(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    return path


def _step(name: str, session: str = "b") -> dict[str, Any]:
    return {"kind": "step", "name": name, "phase": "start", "session_id": session}


def test_progress_follows_the_latest_session_of_the_event_log(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    assert progress_from_events(log, 4, True) is None
    old = [{"kind": "run", "phase": "start", "session_id": "a"}, _step("render", "a")]
    new = [{"kind": "run", "phase": "start", "session_id": "b"}, _step("inspect")]
    assert progress_from_events(_events(log, old + new), 4, True) == ("Checking the file", 0.0)
    found = {"kind": "tool", "name": "find_sounds", "phase": "end", "session_id": "b"}
    chunks = [_step("measure_chunks"), found, found]
    stage, share = progress_from_events(_events(log, old + new + chunks), 4, True) or ("", 0)
    assert stage == "Finding sounds: part 3 of 4" and share == pytest.approx(0.04 + 0.66 / 2)
    narrate = [_step("narrate")]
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


def test_links_to_this_machine_or_its_network_are_refused() -> None:
    for bad in ("ftp://example.org/a.wav", "file:///etc/passwd", "http:///a.wav"):
        with pytest.raises(UnsafeLink, match="http"):
            check_link(bad)
    for inside in ("http://127.0.0.1:8780/", "http://10.0.0.5/a.wav", "http://[::1]/a.wav",
                   "http://169.254.169.254/latest", "http://localhost/a.wav"):  # fmt: skip
        with pytest.raises(UnsafeLink, match="local network"):
            check_link(inside)
    check_link("https://8.8.8.8/a.wav")  # a public address
    check_link("http://127.0.0.1/a.wav", private_ok=True)
    with pytest.raises(UnsafeLink, match="cannot be found"):
        check_link("http://no-such-host.invalid/a.wav")


def test_a_stream_is_saved_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("voxmaris.app.jobs.PROGRESS_EVERY_S", -1.0)  # report every block
    seen: list[int] = []
    target = tmp_path / "in" / "a.wav"
    assert save_stream([b"ab", b"cd"], target, 10, seen.append) == 4
    assert target.read_bytes() == b"abcd" and seen == [2, 4]
    with pytest.raises(TooLarge):
        save_stream([b"abc", b"def"], tmp_path / "big.wav", 5, seen.append)
    assert not list(tmp_path.glob("big.wav*"))


def test_the_run_command_is_the_one_a_person_would_type(tmp_path: Path) -> None:
    rec = Recording(id="reef", file_path="/r/reef.wav", place="-Reef", make_video=False)
    cmd = run_command(rec, tmp_path / "meta.json", tmp_path / "runs")
    assert cmd[1:5] == ["-m", "voxmaris", "run", "/r/reef.wav"] and "--video" not in cmd
    assert "--title=-Reef" in cmd and "--id=reef" in cmd  # a leading dash is not an option
    rec.make_video = True
    assert run_command(rec, tmp_path, tmp_path)[-1] == "--video"


def test_a_failed_run_or_teaser_says_why_in_words(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    assert "exit code 3" in failure(3, tmp_path, log)
    log.write_text("starting\ncommit your changes before making a video:\n M x.py\n")
    assert "committed" in failure(2, tmp_path, log)
    (tmp_path / "summary.json").write_text(json.dumps({"status": "rejected", "reason": "silent"}))
    assert "silent" in failure(1, tmp_path, log)
    (tmp_path / "summary.json").write_text(json.dumps({"status": "needs_triage", "reason": "x"}))
    assert "difficult" in failure(1, tmp_path, log)
    assert video_problem({"video_error": "narration failed:\n trace\nNo module named x"}) == (
        "narration failed: (No module named x)")  # fmt: skip
    assert video_problem({"video_error": "render failed"}) == "render failed"
    assert video_problem({}) == ""


def test_an_update_names_real_fields_and_says_when_the_row_is_gone(tmp_path: Path) -> None:
    sessions = connect(f"sqlite:///{tmp_path / 'db.sqlite'}")
    with sessions.begin() as db:
        db.add(Recording(id="a", place="Reef"))
    assert update(sessions, "a", stage="x") is True and update(sessions, "b", stage="x") is False
    with pytest.raises(ValueError, match="colour"):
        update(sessions, "a", colour="red")


def test_marks_count_the_sounds_answered_per_recording() -> None:
    store = MemoryMarks()
    box = {"begin_s": 1.0}
    store.save("a", "ana", "k1", {"state": "done"}, box)
    store.save("a", "bob", "k1", {"state": "noise"}, box)  # the same sound, twice
    store.save("a", "ana", "k2", {"state": "skip"}, box)  # skipped: not answered
    store.save("b", "ana", "k1", {"state": "done"}, box)
    assert store.answered() == {"a": 1, "b": 1}


@pytest.mark.skipif(_database() is None, reason="needs the database (docker compose up -d)")
def test_postgres_keeps_the_library_and_counts_marks() -> None:
    dsn = _database() or ""
    sessions = connect(dataclasses.replace(_settings(Path()), database=dsn).sqlalchemy_url)
    rec_id = "test-" + os.urandom(4).hex()
    try:
        with sessions.begin() as db:
            db.add(Recording(id=rec_id, place="Reef", named=["Fish"], lat=1.5))
        update(sessions, rec_id, status=Status.READY, groups=[{"title": "g", "total": 2}])
        with sessions() as db:
            row = db.get(Recording, rec_id)
            assert row is not None and row.named == ["Fish"] and row.groups[0]["total"] == 2
            assert row.created_at.tzinfo is not None
        assert isinstance(PostgresMarks(dsn).answered(), dict)
    finally:
        with sessions.begin() as db:
            db.query(Recording).filter_by(id=rec_id).delete()


def _finished(runs: Path, name: str, video: bool = True) -> Path:
    """A finished run of its own recording, in `runs`."""
    home = runs.parent / f"src-{name}"
    home.mkdir(parents=True)
    runs.mkdir(exist_ok=True)
    run = _run(home).rename(runs / name)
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
    sessions = connect(f"sqlite:///{tmp_path / 'db.sqlite'}")
    assert import_runs(sessions, runs) == ["bay", "reef-a"]
    with sessions() as db:
        row = db.get(Recording, "reef-a")
    # it waits for its page; the page job takes the run in (see the setup test)
    assert row is not None and row.status == Status.QUEUED and row.make_video is True
    assert row.duration_s == 120.0 and row.file_name == "rec.wav"
    assert import_runs(sessions, runs) == []  # already there
    assert import_runs(sessions, tmp_path / "none") == []
    assert not files.exists()  # importing makes nothing: the page job does


def test_the_map_is_cut_once_from_the_relief_when_there_is_one(tmp_path: Path) -> None:
    out = tmp_path / "relief.jpg"
    assert media.relief(tmp_path, out) is False
    np.save(tmp_path / "NE1_50M_SR_W.npy", np.zeros((180, 360, 3), np.uint8))
    assert media.relief(tmp_path, out) is True and out.is_file()
    assert media.relief(tmp_path / "elsewhere", out) is True  # already made


# ---- dispatching: Celery, one-off processes, inline ----
def test_celery_queues_each_job_on_its_own_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, list[str], str]] = []
    queue = CeleryDispatch("memory://")

    def send_task(name: str, args: list[str], queue: str) -> None:
        sent.append((name, args, queue))

    monkeypatch.setattr(queue.celery, "send_task", send_task)
    queue("analyse", "reef")
    queue("clips", "reef", "7")
    assert sent == [("voxmaris.analyse", ["reef"], "analyse"),
                    ("voxmaris.clips", ["reef", "7"], "render")]  # fmt: skip
    conf = make_celery("memory://").conf
    assert conf.task_acks_late and conf.worker_prefetch_multiplier == 1
    assert conf.broker_transport_options["visibility_timeout"] >= 24 * 3600
    # a job whose worker dies is tried a few more times, not handed back without end
    assert conf.task_retry_on_worker_lost and not conf.task_reject_on_worker_lost
    assert conf.task_annotations["*"] == {"max_retries": 2, "default_retry_delay": 10}


def test_a_job_that_keeps_losing_its_worker_fails_its_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = _settings(tmp_path)
    sessions = connect(found.database)
    with sessions.begin() as db:
        db.add(Recording(id="maui", place="x", status=Status.QUEUED))
    monkeypatch.setattr(
        tasks,
        "context",
        lambda: Context(sessions, found, InlineDispatch(print), Storage(found.bucket)),
    )
    WorkerLostError = type("WorkerLostError", (Exception,), {})
    tasks.lost(sender=tasks.clips, args=["maui", "5"], exception=WorkerLostError())
    with sessions() as db:
        assert (db.get(Recording, "maui") or Recording()).status == Status.QUEUED  # clips: left
    tasks.lost(sender=tasks.page, args=["maui"], exception=WorkerLostError())
    with sessions() as db:
        rec = db.get(Recording, "maui")
        assert rec is not None and rec.status == Status.FAILED and "more memory" in rec.error
    tasks.lost(sender=tasks.analyse, args=["maui"], exception=ValueError("broken"))
    with sessions() as db:
        assert (db.get(Recording, "maui") or Recording()).error == "Something went wrong: broken"


def test_the_worker_tasks_hand_the_id_to_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[tuple[str, ...]] = []
    monkeypatch.setattr(tasks, "context", lambda: "ctx")
    for name in JOBS:
        monkeypatch.setitem(JOBS, name, lambda ctx, *args, _n=name: ran.append((_n, *args)))
    tasks.fetch("a")
    tasks.analyse("b")
    tasks.page("c")
    tasks.clips("d", "7")
    tasks.setup("all")
    assert ran == [("fetch", "a"), ("analyse", "b"), ("page", "c"), ("clips", "d", "7"),
                   ("setup", "all")]  # fmt: skip


def test_a_one_off_job_runs_what_it_queues_in_the_same_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert job.main(["bake", "x"]) == 2 and "usage" in capsys.readouterr().err
    monkeypatch.setattr(settings, "load", lambda: _settings(tmp_path))
    ran: list[str] = []

    def fake_fetch(ctx: Context, rec_id: str) -> None:
        ran.append(f"fetch {rec_id}")
        ctx.dispatch("analyse", rec_id)

    monkeypatch.setitem(JOBS, "fetch", fake_fetch)
    monkeypatch.setitem(JOBS, "analyse", lambda ctx, rec_id: ran.append(f"analyse {rec_id}"))
    assert job.main(["fetch", "reef"]) == 0
    assert ran == ["fetch reef", "analyse reef"]


def test_the_inline_dispatch_runs_each_job_in_its_own_thread() -> None:
    ran: list[str] = []
    inline = InlineDispatch(lambda job_name, rec_id: ran.append(rec_id))
    inline("fetch", "a")
    inline.threads[0].join()
    assert ran == ["a"]


# ---- the web app, with jobs run inline ----
class _Library:
    def __init__(self, tmp_path: Path, s3: str, code: int = 0, **settings: Any) -> None:
        self.settings = _settings(tmp_path, s3, **settings)
        self.settings.files.mkdir(parents=True)
        self.settings.runs.mkdir()
        (tmp_path / "fixture").mkdir()
        self.fixture = _run(tmp_path / "fixture")
        self.code = code
        self.sessions: sessionmaker[Session] = connect(self.settings.database)
        self.marks = MemoryMarks()
        self.dispatch = InlineDispatch(self.run)
        self.storage = Storage(self.settings.bucket)
        self.storage.ensure()
        self.ctx = Context(self.sessions, self.settings, self.dispatch, self.storage)
        app = create_app(self.settings, self.sessions, self.dispatch, self.marks, self.storage)
        self.client = TestClient(app, follow_redirects=False)
        self.wav = write(tmp_path / "upload.wav", noise(120, RATE), RATE)

    def run(self, name: Job, *args: str) -> None:
        if name != "analyse":
            JOBS[name](self.ctx, *args)
            return

        def command(rec: Recording, meta: Path, runs: Path) -> list[str]:
            return [sys.executable, "-c", FAKE_RUN, str(self.fixture), rec.file_path,
                    str(runs / rec.id), str(self.code)]  # fmt: skip

        analyse(self.ctx, args[0], command=command, poll_s=0.05)

    def wait(self, rec_id: str, *statuses: str) -> dict[str, Any]:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            reply = self.client.get(f"/api/recordings/{rec_id}")
            if reply.status_code == 200 and reply.json()["status"] in statuses:
                return dict(reply.json())
            time.sleep(0.05)
        raise AssertionError(f"{rec_id}: {self.client.get(f'/api/recordings/{rec_id}').json()}")

    def add_upload(self, **body: Any) -> str:
        reply = self.client.post("/api/recordings", json={"place": "Reef", **body})
        assert reply.status_code == 201, reply.json()
        rec_id = str(reply.json()["id"])
        put = self.client.put(f"/api/recordings/{rec_id}/file", content=self.wav.read_bytes())
        assert put.status_code == 200, put.json()
        return rec_id


@pytest.fixture
def library(tmp_path: Path, s3: str) -> _Library:
    return _Library(tmp_path, s3)


def _uploaded(library: _Library) -> tuple[str, dict[str, Any]]:
    """A recording uploaded, analysed and ready to listen to."""
    rec_id = library.add_upload(file_name="Reef 1.wav", lat=20.3, lon=-87.0,
                                place="Palancar reef")  # fmt: skip
    ready = library.wait(rec_id, "ready", "failed")
    assert ready["status"] == "ready", ready["error"]
    return rec_id, ready


@needs_ffmpeg
def test_an_upload_is_analysed_and_its_page_and_media_come_from_the_bucket(
    library: _Library,
) -> None:
    client = library.client
    assert client.get("/").status_code == 200 and "The library" in client.get("/").text
    rec_id, ready = _uploaded(library)
    assert rec_id == "reef-1"
    assert ready["place"] == "Palancar reef" and ready["sounds"] == 7 and ready["video"] is True
    assert ready["video_error"] == "narration failed: (No module named x)"
    assert ready["duration_s"] == 120.0 and ready["groups"] and "file_path" not in ready
    meta = json.loads((library.settings.files / rec_id / "meta.json").read_text())
    assert meta["place"] == "Palancar reef" and meta["lat"] == 20.3
    # the recording, its page and the run's records are in the bucket
    storage = library.storage
    assert _keys(storage, "recordings/") == [f"recordings/{rec_id}/Reef_1.wav"]
    assert f"library/{rec_id}/page/sounds.json" in _keys(storage, f"library/{rec_id}/")
    assert f"runs/{rec_id}/summary.json" in _keys(storage, f"runs/{rec_id}/")
    listing = client.get("/api/recordings").json()
    assert [r["id"] for r in listing["recordings"]] == [rec_id] and listing["map"] is None
    assert _follow(client.get(f"/media/{rec_id}/cover.jpg")).content[:2] == b"\xff\xd8"
    assert _follow(client.get("/media/relief.jpg")).status_code == 404  # no map in this bucket
    moved = client.get(f"/r/{rec_id}")
    assert moved.status_code == 301 and moved.headers["location"] == f"/r/{rec_id}/"
    page = client.get(f"/r/{rec_id}/")
    assert page.status_code == 200 and 'href="/">Library' in page.text
    assert "Download the teaser" in page.text and "video.mp4?download=1" in page.text
    for name in ("index.html", "data.js", "game.js"):
        assert client.get(f"/r/{rec_id}/{name}").status_code == 200, name
    for name in ("overview.png", "video.mp4"):
        assert _follow(client.get(f"/r/{rec_id}/{name}")).status_code == 200, name
    saved = _follow(client.get(f"/r/{rec_id}/video.mp4", params={"download": 1}))
    assert saved.headers["content-disposition"] == f'attachment; filename="{rec_id}-teaser.mp4"'
    assert client.get(f"/r/{rec_id}/secret.txt").status_code == 404


@needs_ffmpeg
def test_clips_come_when_asked_marks_are_kept_and_removing_clears_the_bucket(
    library: _Library,
) -> None:
    client, storage = library.client, library.storage
    rec_id, _ = _uploaded(library)
    assert _follow(client.get(f"/r/{rec_id}/clips/7.jpg")).content[:2] == b"\xff\xd8"
    # a clip not rendered yet is asked of the clips job, and is there when the page tries again
    rendered = library.settings.files / rec_id / "page" / "clips"
    for name in ("6.jpg", "6.m4a", "7.jpg", "7.m4a"):
        (rendered / name).unlink()
        storage.delete(f"library/{rec_id}/page/clips/{name}")
    assert client.get(f"/r/{rec_id}/clips/6.m4a").status_code == 503
    assert client.get(f"/r/{rec_id}/clips/6.m4a").status_code == 503  # asked only once
    library.dispatch.join()
    assert _follow(client.get(f"/r/{rec_id}/clips/6.m4a")).status_code == 200
    assert storage.exists(f"library/{rec_id}/page/clips/7.m4a")  # its group came with it
    assert not storage.exists(f"library/{rec_id}/page/clips/.wanted-6")
    assert client.get(f"/r/{rec_id}/clips/99.jpg").status_code == 404
    assert client.get(f"/r/{rec_id}/clips/1.exe").status_code == 404
    marks = f"/r/{rec_id}/api/marks"
    assert client.put(f"{marks}/2", json={**MARK, "annotator": "ana"}).status_code == 204
    assert client.put(f"{marks}/2", json={**MARK, "label": ""}).status_code == 400
    assert client.put(f"{marks}/99", json=MARK).status_code == 404
    assert client.get(marks, params={"annotator": "ana"}).json()["marks"]["2"]["label"] == "Fish"
    assert client.get("/api/recordings").json()["recordings"][0]["marked"] == 1
    table = client.get(f"/r/{rec_id}/api/selections.txt", params={"annotator": "ana"})
    assert table.text.splitlines()[1].split("\t")[8] == "Fish"
    assert client.delete(f"{marks}/2", params={"annotator": "ana"}).status_code == 204
    assert client.delete(f"{marks}/99").status_code == 404
    assert client.post(f"/api/recordings/{rec_id}/analyse").status_code == 409  # already done
    assert client.delete(f"/api/recordings/{rec_id}").status_code == 204
    assert not (library.settings.files / rec_id).exists()
    assert not (library.settings.runs / rec_id).exists()
    assert _keys(storage, "") == []  # nothing of it left in the bucket
    assert client.get(f"/r/{rec_id}/").status_code == 404


@needs_ffmpeg
def test_a_link_is_downloaded_then_analysed(tmp_path: Path, s3: str) -> None:
    library = _Library(tmp_path, s3, private_links=True)
    www = tmp_path / "www"
    www.mkdir()
    library.wav.rename(www / "bay.flac.wav")
    (www / "junk.wav").write_text("not audio")
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": print})
    handler = functools.partial(quiet, directory=str(www))
    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{site.server_address[1]}"
    add = library.client.post
    try:
        body = {"place": "Bay", "source_url": f"{base}/bay.flac.wav", "make_video": False}
        reply = add("/api/recordings", json=body)
        assert reply.status_code == 201 and reply.json()["id"] == "bay-flac"
        ready = library.wait("bay-flac", "ready", "failed")
        assert ready["status"] == "ready" and ready["file_name"] == "bay.flac.wav"
        assert ready["object_key"] == "recordings/bay-flac/bay.flac.wav"
        assert library.storage.exists(ready["object_key"])
        add("/api/recordings", json={"place": "Gone", "source_url": f"{base}/no.wav"})
        assert library.wait("no", "failed")["error"].startswith("The download failed")
        add("/api/recordings", json={"place": "Junk", "source_url": f"{base}/junk.wav"})
        assert "WAV or FLAC" in library.wait("junk", "failed")["error"]
        # a failed download can be tried again; this one fails the same way
        assert library.client.post("/api/recordings/no/analyse").status_code == 202
        library.wait("no", "failed")
    finally:
        site.shutdown()
        site.server_close()


def test_links_to_the_local_network_are_refused_when_added(library: _Library) -> None:
    body = {"place": "x", "source_url": "http://127.0.0.1/a.wav"}
    reply = library.client.post("/api/recordings", json=body)
    assert reply.status_code == 400 and "local network" in reply.json()["error"]


def test_only_this_machine_s_names_and_pages_may_use_the_app(library: _Library) -> None:
    client = library.client
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400
    body = {"place": "x", "file_name": "a.wav"}
    other = client.post("/api/recordings", json=body, headers={"origin": "https://evil.example"})
    assert other.status_code == 403
    plain = client.post("/api/recordings", content=json.dumps(body),
                        headers={"content-type": "text/plain"})  # fmt: skip
    assert plain.status_code == 400  # a form post from another site cannot pass as JSON
    same = client.post("/api/recordings", json=body, headers={"origin": "http://testserver"})
    assert same.status_code == 201


def test_kept_for_later_waits_until_asked_and_bad_requests_are_refused(library: _Library) -> None:
    client = library.client
    rec_id = library.add_upload(file_name="harbour.flac", analyse=False)
    assert library.wait(rec_id, "waiting")["sample_rate"] == RATE
    assert client.put(f"/api/recordings/{rec_id}/file", content=b"x").status_code == 409
    for body in ({"place": "", "file_name": "a.wav"}, {"place": "a", "file_name": "a.mp3"},
                 {"place": "a", "source_url": "ftp://x/a.wav"}, {"place": "a", "lat": 91},
                 {"place": "a", "lat": "north"}, {"place": "a", "note": "x" * 2001}):  # fmt: skip
        reply = client.post("/api/recordings", json=body)
        assert reply.status_code == 400 and reply.json()["error"], body
    assert client.get("/api/recordings/nope").status_code == 404
    assert client.get("/api/recordings/Bad..Id").status_code == 400
    assert client.get(f"/r/{rec_id}/").status_code == 404  # not ready yet
    assert client.get("/r/nope/clips/1.jpg").status_code == 404


def test_uploads_that_are_too_large_or_cut_short_fail(tmp_path: Path, s3: str) -> None:
    library = _Library(tmp_path, s3, max_bytes=1000)
    client = library.client
    big = client.post("/api/recordings", json={"place": "x", "file_name": "big.wav"}).json()["id"]
    assert client.put(f"/api/recordings/{big}/file", content=b"x" * 2000).status_code == 413
    assert "too large" in library.wait(big, "failed")["error"]
    short = client.post("/api/recordings", json={"place": "x", "file_name": "s.wav"}).json()["id"]
    reply = client.put(f"/api/recordings/{short}/file", content=b"x" * 10,
                       headers={"content-length": "500"})  # fmt: skip
    assert reply.status_code == 400 and "cut short" in library.wait(short, "failed")["error"]
    assert _keys(library.storage, "recordings/") == []  # nothing half-uploaded is kept
    assert client.post(f"/api/recordings/{short}/analyse").status_code == 409  # no file to retry


@needs_ffmpeg
def test_a_failed_analysis_says_why_and_can_be_retried(tmp_path: Path, s3: str) -> None:
    library = _Library(tmp_path, s3, code=1)
    rec_id = library.add_upload(file_name="r.wav")
    assert library.wait(rec_id, "failed")["error"] == "The analysis stopped: the detector broke"
    library.code = 0
    assert library.client.post(f"/api/recordings/{rec_id}/analyse").status_code == 202
    assert library.wait(rec_id, "ready", "failed")["status"] == "ready"


def test_a_recording_is_not_removed_while_it_is_analysed(library: _Library) -> None:
    with library.sessions.begin() as db:
        db.add(Recording(id="busy", place="x", status=Status.ANALYSING))
    assert library.client.delete("/api/recordings/busy").status_code == 409
    assert library.client.post("/api/recordings/busy/analyse").status_code == 409


def test_a_job_for_a_removed_or_waiting_recording_does_nothing(library: _Library) -> None:
    analyse(library.ctx, "nobody")
    fetch(library.ctx, "nobody")
    with library.sessions.begin() as db:
        db.add(Recording(id="later", place="x", status=Status.WAITING))
    analyse(library.ctx, "later")
    assert library.client.get("/api/recordings/later").json()["status"] == "waiting"


@needs_ffmpeg
def test_setup_makes_the_map_and_brings_in_finished_runs_with_their_pages(
    tmp_path: Path, s3: str
) -> None:
    library = _Library(tmp_path, s3)
    library.settings.maps.mkdir()
    np.save(library.settings.maps / "NE1_50M_SR_W.npy", np.zeros((180, 360, 3), np.uint8))
    _finished(library.settings.runs, "bay")
    library.run("setup")
    library.dispatch.join()
    bay = library.wait("bay", "ready", "failed")
    assert bay["status"] == "ready" and bay["place"] == "a test bay" and bay["sounds"] == 5
    assert library.storage.exists("library/relief.jpg")
    assert library.client.get("/api/recordings").json()["map"] is not None
    assert library.client.get("/r/bay/").status_code == 200
    # a library with recordings in it takes runs in again only when asked for all of them
    _finished(library.settings.runs, "cove")
    library.run("setup")
    assert library.client.get("/api/recordings/cove").status_code == 404
    library.run("setup", "all")
    library.dispatch.join()
    assert library.wait("cove", "ready", "failed")["status"] == "ready"


@needs_ffmpeg
def test_a_ready_recording_without_its_page_gets_one_made(library: _Library) -> None:
    run = _finished(library.settings.runs, "old")
    with library.sessions.begin() as db:
        db.add(Recording(id="old", place="x", status=Status.READY, file_path=str(run)))
    assert library.client.get("/r/old/").status_code == 404  # made before pages came from jobs
    library.dispatch.join()
    assert library.wait("old", "ready")["sounds"] == 5
    assert library.client.get("/r/old/").status_code == 200


@needs_ffmpeg
def test_clips_are_rendered_ahead_only_for_sounds_the_page_has(library: _Library) -> None:
    run = _finished(library.settings.runs, "cove")
    out = library.settings.files / "cove" / "page"
    with pytest.raises(PermanentError):
        render_ahead(run, out, 99)
    assert render_ahead(run, out, 2, count=2) == 2  # 2 and 3, of the mid-pitch group
    assert sorted(p.name for p in (out / "clips").glob("*.m4a")) == ["2.m4a", "3.m4a"]
    assert render_ahead(run, out, 2) == 1  # only 4 was left in its group
    library.storage.write("library/cove/page/clips/.wanted-5", b"")
    clips(library.ctx, "cove", "5")
    published = _keys(library.storage, "library/cove/page/clips/")
    assert "library/cove/page/clips/5.m4a" in published
    assert "library/cove/page/clips/.wanted-5" not in published
    # a clip rendered here but never put in the bucket goes there when it is asked for again
    library.storage.delete("library/cove/page/clips/2.m4a")
    clips(library.ctx, "cove", "2")
    assert library.storage.exists("library/cove/page/clips/2.m4a")


def test_a_note_keeps_the_same_clips_from_being_asked_for_twice(
    library: _Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert want_clips(library.storage, "cove", 4) is True
    assert want_clips(library.storage, "cove", 4) is False
    monkeypatch.setattr("voxmaris.app.jobs.AHEAD_FOR_S", -1.0)  # long ago: nothing came of it
    assert want_clips(library.storage, "cove", 4) is True


@needs_ffmpeg
def test_setup_puts_pages_made_before_the_bucket_in_it(library: _Library) -> None:
    run = _finished(library.settings.runs, "old")
    prepare_live(run, library.settings.files / "old" / "page", "/")
    with library.sessions.begin() as db:
        db.add(Recording(id="old", place="x", status=Status.READY))
    assert library.client.get("/r/old/api/marks").status_code == 404  # not in the bucket yet
    library.dispatch.join()
    library.run("setup")
    assert library.storage.exists("library/old/page/sounds.json")


def test_the_bucket_keeps_streams_and_files_and_signs_links(
    library: _Library, tmp_path: Path
) -> None:
    storage = library.storage
    seen: list[int] = []
    storage.put_stream(iter([b"ab", b"", b"cd"]), "a/one.bin", seen.append)
    assert storage.read("a/one.bin") == b"abcd" and seen[-1] == 4
    assert storage.read("a/missing.bin") is None and storage.modified("a/missing.bin") is None
    (tmp_path / "two.txt").write_text("hello")
    storage.put_file(tmp_path / "two.txt", "a/two.txt")
    storage.get_file("a/two.txt", tmp_path / "back" / "two.txt")
    assert (tmp_path / "back" / "two.txt").read_text() == "hello"
    saved = httpx.get(storage.link("a/one.bin", save_as="x.bin"))
    assert saved.content == b"abcd" and "x.bin" in saved.headers["content-disposition"]
    storage.remove("a/")
    assert _keys(storage, "") == []
    storage.ensure()  # already there: nothing happens


# ---- migrations ----
def test_the_migrations_make_exactly_the_table_the_code_expects(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    upgrade(url)
    engine = create_engine(url)
    with engine.connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
    assert version == ScriptDirectory.from_config(_config()).get_current_head()
    upgrade(url)  # nothing to do the second time


def test_a_library_made_before_migrations_is_taken_as_the_first_shape(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    engine = create_engine(url)
    with engine.begin() as connection:  # the table as the first version of the app made it
        command.upgrade(_config(connection), FIRST)
        connection.execute(text("DROP TABLE alembic_version"))
        connection.execute(text("INSERT INTO recordings (id, place, station, habitat, "
                                "recorded_on, note, source_url, file_name, file_path, status, "
                                "stage, progress, error, analyse_on_arrival, make_video, video, "
                                "video_error, named, groups, created_at, updated_at) VALUES "
                                "('kept', 'x', '', '', '', '', '', '', '', 'ready', '', 1, '', 1, "
                                "1, 0, '', '[]', '[]', '2026-11-19', '2026-11-19')"))  # fmt: skip
    upgrade(url)
    with Session(engine) as db:
        kept = db.get(Recording, "kept")
        assert kept is not None and kept.object_key == ""  # nothing lost; the new field is empty


def test_a_new_migration_needs_a_message(capsys: pytest.CaptureFixture[str]) -> None:
    assert migrate_main([]) == 2 and "usage" in capsys.readouterr().err
    assert migrate_main(["old", "x"]) == 2
