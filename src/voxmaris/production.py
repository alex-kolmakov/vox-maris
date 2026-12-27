"""The production floor: many recordings in, one checked teaser for each out.

An agent (agent/producer.py) decides what to do next through the methods below. This code decides
what is allowed, does it, and writes the state down after every step, so a run that was killed
carries on from production.json: finished pictures, clips and teasers are never made again.

  overview   what every recording has and still needs, the open job, money left
  submit     start one GPU job for a stage; returns at once with the job's id
  wait       watch the open job until it ends
  collect    fetch what the job made, check it, and accept or reject each piece
  swap       replace a recording that used up its tries with a spare
  assemble   build teasers from accepted parts, check them and put them in the bucket
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from voxmaris import clips, nebius_run, speech, stills
from voxmaris.agent.still_judge import JUDGE_VERSION
from voxmaris.agent.writer import Writing
from voxmaris.errors import BudgetRefusedError
from voxmaris.nebius_run import SUCCESS, NebiusSettings
from voxmaris.store import atomic_write

PER_ROUND = 2  # still candidates for a recording in one job
TRIES = {"still": 3, "clip": 3, "speech": 2}  # jobs a recording may be in, per stage
MAX_LOST_JOBS = 3  # jobs that failed or lost their machine, in the whole run
MAX_ASKED = 3  # times a job is collected before a missing answer counts as a rejection
WORKER = {"still": ("stills", ".png"), "clip": ("wan", ".mp4"), "speech": ("speech", ".wav")}
# minutes a job may take: to load its models, and for each file. Also what must be left to spend
MINUTES = {"still": (12, 0.5), "clip": (15, 3.0), "speech": (15, 0.1)}
Assemble = Callable[[dict[str, Any], Path, Path], tuple[dict[str, Any], Path]]


class NotAllowedError(Exception):
    """The floor refuses a step; the message says why and what to do instead."""


@dataclass
class Floor:
    folder: Path
    run_id: str
    repo: Path
    settings: NebiusSettings
    writing: Writing
    scripts: dict[str, dict[str, str]]
    make_teaser: Assemble  # (recording, clip, narration folder) -> its checks and the video
    regenerations: int = 2
    poll_s: float = nebius_run.POLL_S
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return self.folder / "production.json"

    def open(self, recordings: list[dict[str, Any]], spares: list[dict[str, Any]]) -> None:
        """Start, or carry on with what an earlier session saved."""
        if self.path.is_file():
            self.state = json.loads(self.path.read_text())
            self._find_job()
            return
        self.state = {
            "recordings": {
                rec["id"]: {"rec": rec, "active": active, "still": "", "clip": "", "speech": "",
                            "teaser": "", "tries": dict.fromkeys(TRIES, 0), "rejected": []}
                for group, active in ((recordings, True), (spares, False))
                for rec in group
            },
            "jobs": [], "log": [],
        }  # fmt: skip
        self._save("opened", {"recordings": len(recordings), "spares": len(spares)})

    def reuse(self, earlier: Path) -> None:
        """Take the accepted stills and narration of an earlier production, so that only clips
        and teasers are made. Does nothing in a run that has already begun."""
        if self.state.get("reused_from") or self.state["jobs"]:
            return
        for i, old in json.loads((earlier / "production.json").read_text())["recordings"].items():
            row = self.state["recordings"].get(i)
            if row is None:
                continue
            row["still"] = old["still"]
            if old["speech"]:
                spoken = json.loads((earlier / old["speech"] / "report.json").read_text())
                if set(spoken) == set(self.scripts[i]):
                    into = self.folder / "reused-speech" / i
                    shutil.copytree(earlier / old["speech"], into, dirs_exist_ok=True)
                    row["speech"] = str(into.relative_to(self.folder))
        self.state["reused_from"] = earlier.name
        self._save("reused", {"from": earlier.name})

    def _find_job(self) -> None:
        """A run killed while it submitted: keep the job if Nebius had answered, else forget it."""
        job = self._open_job()
        if job is None or job["job_id"]:
            return
        started = self.folder / job["name"] / "job.json"
        if started.is_file():
            job["job_id"] = json.loads(started.read_text())["id"]
            for i in job["recordings"]:
                self.state["recordings"][i]["tries"][job["stage"]] += 1
        else:
            self.state["jobs"].remove(job)
        self._save("found again", {"job": job["job_id"] or "never started"})

    def _save(self, did: str, detail: Any) -> None:
        self.state["log"].append({"at": round(time.time(), 1), "did": did, "detail": detail})
        atomic_write(self.path, json.dumps(self.state, indent=1).encode())

    # what is there

    def _rows(self) -> dict[str, dict[str, Any]]:
        return {i: r for i, r in self.state["recordings"].items() if r["active"]}

    def _open_job(self) -> dict[str, Any] | None:
        return next((j for j in self.state["jobs"] if j["state"] == "open"), None)

    def _stuck(self, row: dict[str, Any]) -> bool:
        """Out of tries for something it still lacks, or its teaser failed the last checks."""
        used_up = any(not row[s] and row["tries"][s] >= n for s, n in TRIES.items())
        return used_up or row["teaser"] == "failed"

    def _needs(self, row: dict[str, Any]) -> list[str]:
        if self._stuck(row):
            return ["swap"]
        if row["teaser"]:
            return []
        needs = ["still"] if not row["still"] else ["clip"] if not row["clip"] else []
        needs += [] if row["speech"] else ["speech"]
        return needs or ["teaser"]

    def overview(self) -> dict[str, Any]:
        rows = self._rows()
        job = self._open_job()
        needs: dict[str, list[str]] = {}
        for i, row in rows.items():
            for need in self._needs(row):
                needs.setdefault(need, []).append(i)
        return {
            "finished": [i for i, r in rows.items() if r["teaser"] and not self._stuck(r)],
            "needs": needs,
            "tries_used": {i: r["tries"] for i, r in rows.items() if self._needs(r)},
            "last_rejection": {i: r["rejected"][-1] for i, r in rows.items() if r["rejected"]},
            "spares": self._spares(),
            "open_job": {k: job[k] for k in ("stage", "job_id", "recordings")} if job else None,
        }

    def _spares(self) -> list[str]:
        return [i for i, r in self.state["recordings"].items()
                if not r["active"] and not r.get("retired")]  # fmt: skip

    def finished(self) -> bool:
        """Nothing is left that could still be done."""
        if self._open_job():
            return False
        needs = [need for row in self._rows().values() for need in self._needs(row)]
        return not needs or (set(needs) == {"swap"} and not self._spares())

    # GPU jobs

    def submit(self, stage: str, recordings: list[str]) -> dict[str, Any]:
        """One job for a stage. Returns at once; the machine takes minutes to start."""
        if stage not in WORKER:
            raise NotAllowedError(f"there is no stage {stage!r}; stages: {sorted(WORKER)}")
        if self._open_job():
            raise NotAllowedError("a job is open; wait for it and collect it first")
        rows = self._rows()
        wrong = [i for i in recordings if i not in rows or stage not in self._needs(rows[i])]
        if wrong or not recordings:
            raise NotAllowedError(f"these do not need a {stage} now: {wrong or 'none given'}")
        lost = sum(job["state"] == "lost" for job in self.state["jobs"])
        if lost >= MAX_LOST_JOBS:
            raise NotAllowedError(f"{lost} jobs were lost; a person has to look at why")
        name = f"{stage}-{len(self.state['jobs'])}"
        folder = self.folder / name
        folder.mkdir(exist_ok=True)
        requests = self._requests(stage, recordings)
        (folder / "requests.json").write_text(json.dumps(requests, indent=1))
        worker, _ = WORKER[stage]
        load, each = MINUTES[stage]
        settings = replace(self.settings, timeout=f"{round(load + each * len(requests))}m")
        run_id = f"{self.run_id}-{name}"
        job = {
            "name": name, "stage": stage, "recordings": recordings, "run_id": run_id,
            "job_id": "", "state": "open", "ended": "", "asked": 0,
        }  # fmt: skip
        # saved before it is billed, so a run killed in between finds its job again
        self.state["jobs"].append(job)
        self._save("submitting", {"stage": stage, "recordings": recordings})
        try:
            nebius_run.check(run_id, folder, self.repo, settings, worker)
            job["job_id"] = nebius_run.submit(run_id, folder, self.repo, settings, worker)
        except BudgetRefusedError as exc:
            self.state["jobs"].remove(job)
            self._save("refused", str(exc))
            raise NotAllowedError(f"no money for this job: {exc}") from exc
        for i in recordings:
            rows[i]["tries"][stage] += 1
        self._save("submitted", {"job": job["job_id"], "stage": stage, "recordings": recordings})
        return {"job_id": job["job_id"], "stage": stage, "files": len(requests)}

    def _requests(self, stage: str, recordings: list[str]) -> list[dict[str, Any]]:
        rows = self._rows()
        requests: list[dict[str, Any]] = []
        for i in recordings:
            row, tries = rows[i], rows[i]["tries"][stage]
            if stage == "still":
                requests += stills.plan([row["rec"]], PER_ROUND, tries)
            elif stage == "clip":
                requests += clips.plan([{**row["rec"], "still": row["still"]}], tries)
            else:
                requests += speech.plan({i: self.scripts[i]}, self.regenerations)
        return requests

    def wait(self) -> dict[str, Any]:
        """Watch the open job until it ends."""
        job = self._open_job()
        if job is None:
            raise NotAllowedError("no job is open")
        data = nebius_run.watch(
            job["job_id"], self.folder / job["name"], self.settings, self.poll_s
        )
        job["ended"] = nebius_run.state_of(data)
        self._save("job ended", {"job": job["job_id"], "state": job["ended"]})
        return {"job_id": job["job_id"], "state": job["ended"]}

    def collect(self) -> dict[str, Any]:
        """Fetch and check what the ended job made. A piece the judge gave no answer about stays
        unchecked: collect again to ask once more."""
        job = self._open_job()
        if job is None:
            raise NotAllowedError("no job is open")
        if not job["ended"]:
            raise NotAllowedError("the job has not ended; wait for it")
        rows = self.state["recordings"]
        if job["ended"] not in SUCCESS:
            job["state"] = "lost"
            for i in job["recordings"]:  # not the recording's fault
                rows[i]["tries"][job["stage"]] -= 1
            self._save("job lost", {"job": job["job_id"], "state": job["ended"]})
            return {"job": job["ended"], "note": "nothing was made; submit it again"}
        folder = self.folder / job["name"]
        requests = json.loads((folder / "requests.json").read_text())
        _, suffix = WORKER[job["stage"]]
        missing = [f"{r['name']}{suffix}" for r in requests
                   if not (folder / f"{r['name']}{suffix}").is_file()]  # fmt: skip
        if missing or not (folder / "report.json").is_file():
            nebius_run.fetch_files(job["run_id"], [*missing, "report.json"], folder, self.settings)
        accept = {"still": self._stills, "clip": self._clips, "speech": self._speech}
        unchecked = accept[job["stage"]](job, folder, requests)
        job["asked"] += 1
        if unchecked and job["asked"] >= MAX_ASKED:  # without an answer nothing is accepted
            for i in unchecked:
                self._reject(i, job["stage"], job["name"], ["the judge never answered"])
            unchecked = []
        if not unchecked:
            job["state"] = "done"
        got = [i for i in job["recordings"] if rows[i][job["stage"]]]
        result = {
            "accepted": got, "not_checked_yet": unchecked,
            "rejected": {i: rows[i]["rejected"][-1] for i in job["recordings"]
                         if i not in got and i not in unchecked and rows[i]["rejected"]},
        }  # fmt: skip
        self._save("collected", {"job": job["job_id"], **result})
        return result

    def _reject(self, recording: str, stage: str, name: str, faults: list[str]) -> None:
        note = {"stage": stage, "name": name, "faults": faults}
        rejected = self.state["recordings"][recording]["rejected"]
        if note not in rejected:
            rejected.append(note)

    def _stills(
        self, job: dict[str, Any], folder: Path, requests: list[dict[str, Any]]
    ) -> list[str]:
        rows = self.state["recordings"]
        recs = [rows[i]["rec"] for i in job["recordings"]]
        pictures = {r["name"]: folder / f"{r['name']}.png" for r in requests}
        verdicts = stills.judge_all(
            pictures, recs, folder / "verdicts.json", self.writing, one_is_enough=True
        )
        unchecked = []
        for i in job["recordings"]:
            mine = {n: v for n, v in verdicts.items() if n.rsplit("-", 1)[0] == i}
            passed = [n for n, v in mine.items() if v["passed"]]
            if passed:
                rows[i]["still"] = f"{job['run_id']}/{passed[0]}"
            elif any(not v["judged"] for v in mine.values()):
                unchecked.append(i)
            for n, v in mine.items():
                if v["judged"] and not v["passed"]:
                    self._reject(i, "still", n, v["faults"])
        return unchecked

    def _clips(
        self, job: dict[str, Any], folder: Path, requests: list[dict[str, Any]]
    ) -> list[str]:
        rows = self.state["recordings"]
        path = folder / "verdicts.json"
        kept = json.loads(path.read_text()) if path.is_file() else {}
        names = dict(zip(job["recordings"], (r["name"] for r in requests), strict=True))

        def answered(name: str) -> bool:
            row = kept.get(name, {})
            return bool(row.get("judged")) and row["judge"] == JUDGE_VERSION

        for pause in (0.0, *stills.ASK_AGAIN_S):
            waiting = [i for i, name in names.items() if not answered(name)]
            if not waiting:
                break
            time.sleep(pause)
            asked = stills.side_by_side(
                lambda i: clips.check(folder / f"{names[i]}.mp4", rows[i]["rec"], self.writing),
                waiting,
            )
            for i, found in asked:
                kept[names[i]] = found
                path.write_text(json.dumps(kept, indent=1))
        unchecked = []
        for i, name in names.items():
            if kept[name]["passed"]:
                rows[i]["clip"] = str((folder / f"{name}.mp4").relative_to(self.folder))
            elif kept[name]["judged"]:
                self._reject(i, "clip", name, kept[name]["faults"])
            else:
                unchecked.append(i)
        return unchecked

    def _speech(
        self, job: dict[str, Any], folder: Path, requests: list[dict[str, Any]]
    ) -> list[str]:
        unheard = speech.unpack({i: self.scripts[i] for i in job["recordings"]}, folder)
        for i in job["recordings"]:
            bad = [name for name in unheard if name.split(".")[0] == i]
            if bad:
                self._reject(i, "speech", ", ".join(bad), ["not_heard_back"])
            else:
                self.state["recordings"][i]["speech"] = str((folder / i).relative_to(self.folder))
        return []

    # without a GPU

    def swap(self, recording: str, spare: str, reason: str) -> dict[str, Any]:
        """Give up on a recording and bring in a spare."""
        rows = self.state["recordings"]
        if recording not in self._rows() or not self._stuck(rows[recording]):
            raise NotAllowedError(f"{recording} still has tries left; use them first")
        if spare not in self._spares():
            raise NotAllowedError(f"{spare} is not a free spare; spares: {self._spares()}")
        rows[recording].update(active=False, retired=reason)
        rows[spare]["active"] = True
        self._save("swapped", {"out": recording, "in": spare, "reason": reason})
        return {"out": recording, "in": spare}

    def assemble(self, recordings: list[str]) -> dict[str, Any]:
        """Teasers from accepted parts. One that fails its checks is not published."""
        rows = self._rows()
        wrong = [i for i in recordings if i not in rows or self._needs(rows[i]) != ["teaser"]]
        if wrong or not recordings:
            raise NotAllowedError(f"these are not ready for a teaser: {wrong or 'none given'}")
        done: dict[str, Any] = {}
        for i in recordings:
            row = rows[i]
            checks, video = self.make_teaser(
                row["rec"], self.folder / row["clip"], self.folder / row["speech"]
            )
            if checks["passed"]:
                key = f"runs/{self.run_id}/teasers/{i}.mp4"
                row["teaser"] = nebius_run.upload(video, key, self.settings)
                done[i] = "published"
            else:
                row["teaser"] = "failed"
                failed = [k for k, v in checks.items() if v is False] + checks["script_issues"]
                self._reject(i, "teaser", video.name, failed)
                done[i] = {"failed": failed}
            self._save("assembled", {i: done[i]})
        return done
