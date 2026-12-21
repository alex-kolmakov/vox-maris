"""Homework 3: 200 whale-watching illustrations on Spot H100 Jobs, with one Job interrupted.

Plan:
  * 4 groups of 50 orders, at most 2 Spot Jobs at once (the account's preemptible quota).
  * g1 runs the course's pausing worker: it saves 5 pictures and waits. We cancel it, snapshot
    the complete PNGs and give a replacement Job (g1-resume) only the missing orders.
  * Every finished group is judged at once with the order's own brief. Limits on budget,
    deadline and pass rate are checked between polls; any of them stops new submissions.
  * summary.json follows the homework template; run-details.json keeps the evidence.

Rerunning with the same RUN_ID reopens the same Jobs (the course helpers keep Job receipts),
reuses the saved snapshot and the cached verdicts. Nothing is drawn twice.

    uv run python run.py              # dry: prints the plan and the cost estimate
    uv run python run.py --go         # submits paid Spot Jobs
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
COURSE = HERE / "course"
sys.path[:0] = [
    str(COURSE / "03-batch-media-generation-at-scale" / "code"),
    str(COURSE / "01-consistent-media-generation-on-serverless-gpus" / "code"),
]

from batch_costs import review_picture  # noqa: E402
from batch_inference import load_kids  # noqa: E402
from batch_jobs import TERMINAL, Order, SpotBatch, read_rows  # noqa: E402
from module2 import INSTRUCTIONS, LLMPrice, Review, judge_model  # noqa: E402
from pydantic_ai import Agent, NativeOutput  # noqa: E402
from spot_resume import (  # noqa: E402
    cancel_and_wait,
    drawn_order_ids,
    fingerprints,
    finished_time,
    first_snapshot,
    job_info,
    picture_keys,
    submit_pausing_worker,
)

from make_orders import brief  # noqa: E402

# --- settings --------------------------------------------------------------------------------
RUN_ID = os.getenv("RUN_ID", "hw3-whales-1")
BUCKET = os.getenv("BUCKET", "voxmaris")
GROUP_SIZE = 50
SLOTS = 2  # preemptible VMs available at once in eu-north1
INTERRUPTED = "g1"
RESUME = "g1-resume"
PAUSE_AFTER = 5

# Limits, chosen before launch.
BUDGET_USD = 5.00
DEADLINE_MIN = 120
MIN_PASS_RATE = 0.50
MIN_REVIEWS_FOR_RATE = 20  # don't stop on the first handful of verdicts
# The floor is checked per group, on groups drawn with prompt v2 only (see make_orders.py).
# Prompt v1 failed the judge on almost every picture; the run was paused at 15:20 UTC,
# the prompt changed for the 145 orders not yet drawn, and the floor moved to v2 groups.
FLOOR_GROUPS = {"g1-resume", "g3", "g4"}

# Prices. Spot H100 eu-north1 from the Nebius Spot price API, effective 2026-12-21 14:46 UTC.
SPOT_USD_PER_HOUR = float(os.getenv("SPOT_RATE", "1.935"))
# Judge (google/gemma-3-27b-it) token prices as used in the course's lesson 3.3 notebook.
JUDGE_PRICE = LLMPrice(input_per_m=0.10, output_per_m=0.30)
EXPECTED_JOB_MIN = 10  # lesson 3.3: ~6.6 min startup + load, then ~1 s per picture

REVIEW_CONCURRENCY = 8
POLL_S = 10


def make_judge() -> Agent:
    """The course's judge (same model, instructions and Review schema) with NativeOutput.

    The course's live_judge() uses PromptedOutput, which adds its format prompt as a second
    system message. Token Factory's Gemma template now rejects two system messages in a row
    ("Conversation roles must alternate"), so the schema goes only through response_format.
    """
    return Agent(
        judge_model(),
        output_type=NativeOutput(Review),
        instructions=INSTRUCTIONS,
        model_settings={"temperature": 0},
    )


def log(message: str) -> None:
    print(f"{datetime.now(UTC):%H:%M:%S} {message}", flush=True)


def created_at(job: dict) -> datetime:
    return datetime.fromisoformat(job["metadata"]["created_at"])


class Run:
    def __init__(self, batch: SpotBatch, orders: list[Order]) -> None:
        self.batch = batch
        self.index = {o["id"]: i for i, o in enumerate(orders)}
        self.by_id = {o["id"]: o for o in orders}
        self.groups: dict[str, list[Order]] = {
            f"g{n + 1}": orders[start : start + GROUP_SIZE]
            for n, start in enumerate(range(0, len(orders), GROUP_SIZE))
        }
        # A group already submitted keeps the rows it was sent (its prompts may be v1).
        for label in self.groups:
            shard = batch.folder / f"{label}.csv"
            if shard.exists():
                self.groups[label] = read_rows(shard)
        self.queue = list(self.groups)
        self.jobs: dict[str, str] = {}
        self.before: dict | None = None
        self.reviewed_groups: set[str] = set()
        self.reviews: dict[str, dict] = {}  # order id -> review
        self.stop_reason: str | None = None
        self.peak_seen = 0

    # --- Jobs ---------------------------------------------------------------------------------
    def submit(self, label: str) -> None:
        orders = self.groups[label]
        if label == INTERRUPTED:
            job = submit_pausing_worker(self.batch, label, orders, pause_after=PAUSE_AFTER)
        else:
            job = self.batch.submit(label, orders)
        self.jobs[label] = job
        log(f"submitted {label}: {len(orders)} orders -> {job}")

    def states(self) -> dict[str, str]:
        return {label: job_info(job)["status"]["state"] for label, job in self.jobs.items()}

    def interrupt_if_ready(self, states: dict[str, str]) -> None:
        """Cancel g1 once its checkpoint pictures are in the bucket, then queue the rest."""
        if self.before is not None or INTERRUPTED not in self.jobs:
            return
        saved = sum(1 for _ in picture_keys(self.batch, INTERRUPTED))
        if saved < PAUSE_AFTER and states[INTERRUPTED] not in TERMINAL:
            return
        log(f"{INTERRUPTED}: {saved} pictures in the bucket, cancelling")
        state = cancel_and_wait(self.jobs[INTERRUPTED], INTERRUPTED)
        self.before = first_snapshot(self.batch, INTERRUPTED)
        # Missing orders go out with their current row from orders.csv (prompt v2).
        remaining = [
            self.by_id[o["id"]] for o in self.groups[INTERRUPTED] if o["id"] not in self.before
        ]
        log(f"{INTERRUPTED} {state}: {len(self.before)} complete, {len(remaining)} to resume")
        if remaining:
            self.groups[RESUME] = remaining
            self.queue.insert(0, RESUME)

    # --- money and time -----------------------------------------------------------------------
    def gpu_seconds(self) -> float:
        """Create-to-finish time of every Job; running Jobs count up to now."""
        total = 0.0
        for label, job_id in self.jobs.items():
            job = job_info(job_id)
            if job["status"]["state"] in TERMINAL:
                fallback = "before-resume.json" if label == INTERRUPTED else None
                end = finished_time(self.batch, label, job, fallback_key=fallback)
            else:
                end = datetime.now(UTC)
            total += (end - created_at(job)).total_seconds()
        return total

    def judge_usd(self) -> float:
        return sum(
            JUDGE_PRICE.cost(r.get("tokens_in", 0), r.get("tokens_out", 0))
            for r in self.reviews.values()
        )

    def spend(self) -> float:
        return self.gpu_seconds() / 3600 * SPOT_USD_PER_HOUR + self.judge_usd()

    def start(self) -> datetime | None:
        times = [created_at(job_info(j)) for j in self.jobs.values()]
        return min(times) if times else None

    def pass_rate(self) -> tuple[int, int]:
        verdicts = [r["verdict"] for r in self.reviews.values()]
        judged = [v for v in verdicts if v not in {"MISSING", "INVALID"}]
        return verdicts.count("PASS"), len(judged)

    def check_limits(self) -> None:
        start = self.start()
        if start and (datetime.now(UTC) - start).total_seconds() > DEADLINE_MIN * 60:
            self.stop_reason = f"deadline of {DEADLINE_MIN} min reached"
        elif (spent := self.spend()) > BUDGET_USD:
            self.stop_reason = f"budget of ${BUDGET_USD:.2f} reached (${spent:.2f})"
        else:
            for label in sorted(FLOOR_GROUPS & self.reviewed_groups):
                verdicts = [r["verdict"] for r in self.reviews.values() if r["group"] == label]
                judged = [v for v in verdicts if v not in {"MISSING", "INVALID"}]
                passed = judged.count("PASS")
                if len(judged) >= MIN_REVIEWS_FOR_RATE and passed / len(judged) < MIN_PASS_RATE:
                    self.stop_reason = (
                        f"{label} pass rate {passed}/{len(judged)} below the minimum "
                        f"{MIN_PASS_RATE:.0%}"
                    )
                    break

    # --- judging ------------------------------------------------------------------------------
    async def review_group(self, judge, label: str) -> None:
        """Judge every complete PNG a group saved; the course helper caches each verdict."""
        if label == INTERRUPTED:
            ids = sorted(self.before or {})
        else:
            ids = sorted(fingerprints(self.batch, label))
        gate = asyncio.Semaphore(REVIEW_CONCURRENCY)

        async def one(order_id: str) -> None:
            order = self.by_id[order_id]
            async with gate:
                review = await review_picture(
                    self.batch,
                    label,
                    self.jobs[label],
                    order,
                    judge,
                    brief=brief(order, self.index[order_id]),
                )
            self.reviews[order_id] = {**review, "group": label}

        await asyncio.gather(*(one(i) for i in ids))
        passed = sum(self.reviews[i]["verdict"] == "PASS" for i in ids)
        log(f"judged {label}: {passed}/{len(ids)} PASS")
        self.reviewed_groups.add(label)

    # --- the loop -----------------------------------------------------------------------------
    async def run(self) -> None:
        judge = make_judge()
        while True:
            states = self.states()
            self.interrupt_if_ready(states)
            states = self.states()
            active = [lbl for lbl, s in states.items() if s not in TERMINAL]
            self.peak_seen = max(self.peak_seen, len(active))

            for label, state in states.items():
                if state in TERMINAL and label not in self.reviewed_groups:
                    if label == INTERRUPTED and self.before is None:
                        continue
                    log(f"{label} {state}")
                    await self.review_group(judge, label)

            if self.stop_reason is None:
                self.check_limits()
            if self.stop_reason:
                for label in active:
                    log(f"stopping: {self.stop_reason}; cancelling {label}")
                    cancel_and_wait(self.jobs[label], label)
                break

            while self.queue and len(active) < SLOTS:
                label = self.queue.pop(0)
                self.submit(label)
                active.append(label)
            self.peak_seen = max(self.peak_seen, len(active))

            if not self.queue and not active:
                break
            await asyncio.sleep(POLL_S)

    # --- evidence -----------------------------------------------------------------------------
    def peak_parallel(self) -> int:
        """Most Jobs alive at once, from their create and finish times."""
        events = []
        for label, job_id in self.jobs.items():
            job = job_info(job_id)
            fallback = "before-resume.json" if label == INTERRUPTED else None
            events.append((created_at(job), 1))
            events.append((finished_time(self.batch, label, job, fallback_key=fallback), -1))
        peak = now = 0
        for _, step in sorted(events, key=lambda e: (e[0], e[1])):
            now += step
            peak = max(peak, now)
        return peak

    def report(self, ended: datetime) -> tuple[dict, dict]:
        complete: dict[str, str] = {}  # order id -> group that saved its PNG
        for label in self.jobs:
            saved = self.before if label == INTERRUPTED else fingerprints(self.batch, label)
            for order_id in saved or {}:
                complete.setdefault(order_id, label)
        drawn = drawn_order_ids(self.batch, RESUME) if RESUME in self.jobs else set()
        before = set(self.before or {})
        redrawn = sorted(drawn & before)
        unchanged = fingerprints(self.batch, INTERRUPTED) == self.before if self.before else None
        passed, judged = self.pass_rate()
        gpu_s = self.gpu_seconds()
        gpu_usd = gpu_s / 3600 * SPOT_USD_PER_HOUR
        judge_usd = self.judge_usd()
        start = self.start()
        outcome = self.stop_reason or (
            f"all {len(complete)} orders have a complete picture"
            if len(complete) == len(self.by_id)
            else f"queue finished with {len(complete)} of {len(self.by_id)} pictures"
        )
        summary = {
            "records": len(self.by_id),
            "completed_records": len(complete),
            "outcome": outcome,
            "job_ids": list(self.jobs.values()),
            "peak_parallel_jobs": self.peak_parallel(),
            "actual_wall_min": round((ended - start).total_seconds() / 60, 1),
            "total_cost_usd": round(gpu_usd + judge_usd, 4),
            "accepted_illustrations": passed,
            "reviewed_illustrations": judged,
            "completed_before_interruption": sorted(before),
            "generated_on_resume": sorted(drawn),
            "regenerated_count": len(redrawn),
        }
        details = {
            "run_id": self.batch.run_id,
            "bucket_prefix": f"s3://{self.batch.bucket}/{self.batch.prefix}/",
            "jobs": self.jobs,
            "job_states": self.states(),
            "groups": {label: [o["id"] for o in rows] for label, rows in self.groups.items()},
            "first_submission": start.isoformat(),
            "ended": ended.isoformat(),
            "limits": {
                "budget_usd": BUDGET_USD,
                "deadline_min": DEADLINE_MIN,
                "min_pass_rate": MIN_PASS_RATE,
                "min_pass_rate_applies_to": sorted(FLOOR_GROUPS),
            },
            "stop_reason": self.stop_reason,
            "resume_check": {
                "assigned_on_resume": [o["id"] for o in self.groups.get(RESUME, [])],
                "redrawn_ids": redrawn,
                "originals_unchanged": unchanged,
            },
            "cost": {
                "basis": "create-to-finish time of every Job x Spot rate, plus judge tokens",
                "gpu_hours": round(gpu_s / 3600, 4),
                "spot_usd_per_gpu_hour": SPOT_USD_PER_HOUR,
                "gpu_usd": round(gpu_usd, 4),
                "judge_usd": round(judge_usd, 5),
                "judge_price_per_m_tokens": JUDGE_PRICE.model_dump(),
            },
            "verdicts": {i: r["verdict"] for i, r in sorted(self.reviews.items())},
            "missing": sorted(set(self.by_id) - set(complete)),
        }
        return summary, details


def preflight(n_orders: int) -> None:
    jobs = -(-n_orders // GROUP_SIZE) + 1  # groups plus the replacement
    gpu = jobs * EXPECTED_JOB_MIN / 60 * SPOT_USD_PER_HOUR
    judge = n_orders * JUDGE_PRICE.cost(2000, 200)
    log(
        f"plan: {jobs} Jobs ({SLOTS} at once), ~{EXPECTED_JOB_MIN} min each -> "
        f"~${gpu:.2f} GPU + ~${judge:.2f} judge; budget ${BUDGET_USD:.2f}, "
        f"deadline {DEADLINE_MIN} min, min pass rate {MIN_PASS_RATE:.0%}"
    )
    if gpu + judge > BUDGET_USD:
        raise SystemExit("The estimate is over budget: change the plan before renting a GPU.")


async def main() -> None:
    orders_csv = HERE / "data" / "orders.csv"
    orders = read_rows(orders_csv)
    load_kids(len(orders), orders_csv)  # the worker's own validation, before any GPU
    preflight(len(orders))
    batch = SpotBatch(BUCKET, run_id=RUN_ID)
    batch.show_account()
    if "--go" not in sys.argv:
        log("dry run: add --go to submit paid Spot Jobs")
        return

    run = Run(batch, orders)
    await run.run()
    summary, details = run.report(datetime.now(UTC))
    for name, data in (("summary.json", summary), ("run-details.json", details)):
        text = json.dumps(data, indent=2)
        (HERE / name).write_text(text + "\n")
        batch.s3.put_object(
            Bucket=batch.bucket,
            Key=f"{batch.prefix}/homework-{name}",
            Body=text.encode(),
            ContentType="application/json",
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    t0 = time.monotonic()
    asyncio.run(main())
    log(f"done in {(time.monotonic() - t0) / 60:.1f} min")
