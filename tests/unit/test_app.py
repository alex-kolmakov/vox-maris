"""The library app: the jobs (download, analyse, import), how they are dispatched, and the web app
that adds recordings, hands their work to the jobs and serves each listening page with its marks.

The database is SQLite in a temporary folder and `voxmaris run` is a stand-in script, so these
run without Docker and in seconds; the Postgres test runs when the database is up."""

from __future__ import annotations

import dataclasses
import json
import os
import socket
import sys
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol

import httpx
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
from tests.unit.test_listen_page import RATE, _database, _run, needs_ffmpeg
from voxmaris.app import tasks
from voxmaris.app.db import Base, Recording, Status, connect, update
from voxmaris.app.dispatch import InlineDispatch, Job
from voxmaris.app.jobs import (
    JOBS,
    NO_BACKGROUND,
    Context,
    TooLarge,
    UnsafeLink,
    _reply_name,
    analyse,
    check_link,
    new_id,
    safe_name,
    save_stream,
    teaser,
)
from voxmaris.app.migrate import FIRST, _config, upgrade
from voxmaris.app.settings import Settings
from voxmaris.app.storage import Bucket, Storage
from voxmaris.app.web import create_app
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


# ---- dispatching: Celery, one-off processes, inline ----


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
        self.backgrounds: Path | None = None  # the teaser job runs only when a test gives clips
        self.teasers: list[Path] = []

    def run(self, name: Job, *args: str) -> None:
        if name == "teaser":
            if self.backgrounds is not None:
                teaser(self.ctx, args[0], command=self._teaser, backgrounds=self.backgrounds)
            return
        if name != "analyse":
            JOBS[name](self.ctx, *args)
            return

        def command(rec: Recording, meta: Path, runs: Path) -> list[str]:
            return [sys.executable, "-c", FAKE_RUN, str(self.fixture), rec.file_path,
                    str(runs / rec.id), str(self.code)]  # fmt: skip

        analyse(self.ctx, args[0], command=command, poll_s=0.05)

    def _teaser(self, rec: Recording, clip: Path, settings: Settings) -> list[str]:
        """Stands in for `voxmaris teaser`: notes the clip and writes a recognisable video."""
        self.teasers.append(clip)
        out = settings.runs / f"{rec.id}-teaser" / "artifacts" / "video.mp4"
        return [sys.executable, "-c", f"import pathlib; p=pathlib.Path({str(out)!r}); "
                "p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'vertical teaser')"]  # fmt: skip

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
    # each sound can be found in the original: the page knows the file it came from
    data = client.get(f"/r/{rec_id}/data.js").text
    assert '"originals": [{"name": "Reef_1.wav"' in data
    # each sound has its own link, to ask someone what it is
    shared = client.get(f"/r/{rec_id}/s/3")
    assert (
        shared.status_code == 200 and f'<base href="http://testserver/r/{rec_id}/">' in shared.text
    )
    assert f'content="http://testserver/r/{rec_id}/clips/3.jpg"' in shared.text
    assert client.get(f"/r/{rec_id}/s/999").status_code == 404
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


def test_a_recording_is_not_removed_while_it_is_analysed(library: _Library) -> None:
    with library.sessions.begin() as db:
        db.add(Recording(id="busy", place="x", status=Status.ANALYSING))
    assert library.client.delete("/api/recordings/busy").status_code == 409
    assert library.client.post("/api/recordings/busy/analyse").status_code == 409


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


@needs_ffmpeg
def test_the_teaser_uses_the_clip_made_for_the_place_and_becomes_the_video(
    library: _Library, tmp_path: Path
) -> None:
    from voxmaris.tools.background_clip import keep_for_place, remember_place  # noqa: PLC0415

    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "far.mp4").write_bytes(b"x")
    remember_place(clips, "far", {"place": "Elsewhere", "lat": -30.0, "lon": 150.0, "depth_m": 30})
    (tmp_path / "made.mp4").write_bytes(b"x")
    here = {"place": "Palancar", "lat": 20.31, "lon": -87.01, "depth_m": 30}
    keep_for_place(clips, "here", tmp_path / "made.mp4", here)
    library.backgrounds = clips
    rec_id, _ = _uploaded(library)
    library.dispatch.join()  # the teaser job runs after the page is ready
    ready = library.wait(rec_id, "ready")
    assert library.teasers == [clips / "here.mp4"]  # its own place's clip, never a new one
    artifacts = library.settings.runs / rec_id / "artifacts"
    assert (artifacts / "video.mp4").read_bytes() == b"vertical teaser"
    assert (artifacts / "video-landscape.mp4").is_file()  # the analysis's own video is kept
    assert ready["video"] is True and ready["video_error"] == ""


def test_without_a_clip_the_teaser_says_how_to_get_one(library: _Library, tmp_path: Path) -> None:
    library.backgrounds = tmp_path / "no-clips"
    library.backgrounds.mkdir()
    rec_id, _ = _uploaded(library)
    library.dispatch.join()
    ready = library.wait(rec_id, "ready")
    assert library.teasers == [] and ready["video_error"] == NO_BACKGROUND
