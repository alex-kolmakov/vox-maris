"""What the project has spent on Nebius against the owner's ceilings, checked before every job.

GPU: each job's time from creation to finish times that hour's published spot price. This is an
estimate, not the bill. Costs are kept in spend.json, because Nebius publishes only the last 30
days of prices. Language model calls: what the runs' own budget journals say.

The ceilings are in spend-limits.json in the data folder, for example
{"gpu": 15, "token_factory": 15, "total": 12, "token_factory_before": 0.3}
where `token_factory_before` is money spent outside any run. Without the file nothing is started.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from voxmaris.errors import BudgetRefusedError

SPOT_H100 = "sku-e00ljkedv5qtbwhikuoct"  # preemptible H100, eu-north1
OLDEST_PRICE = 2.99  # the 30-day high, for a job older than the published prices
CANCELLED_HOURS = 0.667  # a cancelled job has no finish time; a high guess
HOSTED = "hosted-model.txt"  # in every run whose model calls count against the ceiling
HOSTED_RUNS = ("stills-*", "scenes-*", "clips-*", "capstone-*")  # runs from before that file
Call = Callable[[list[str]], dict[str, Any]]


def _call(profile: str) -> Call:
    def ask(args: list[str]) -> dict[str, Any]:
        done = subprocess.run(  # noqa: S603  (fixed argument list, no shell)
            ["nebius", "--profile", profile, *args, "--format", "json"],  # noqa: S607
            capture_output=True, text=True, check=True, timeout=120,
        )  # fmt: skip
        found: dict[str, Any] = json.loads(done.stdout)
        return found

    return ask


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text[:19]).replace(tzinfo=UTC)


class Spend:
    def __init__(self, data: Path, profile: str, call: Call | None = None) -> None:
        self.data = data
        self.call = call or _call(profile)

    def price(self) -> float:
        """The spot price of an H100 hour now."""
        listed = self.call(["billing", "v1alpha1", "spot-price", "list", "--all"])["items"]
        return next(float(i["price"]["value"]) for i in listed if i["sku_id"] == SPOT_H100)

    def _prices(self) -> list[tuple[datetime, float]]:
        start = (datetime.now(UTC) - timedelta(days=29)).strftime("%Y-%m-%dT%H:00:00Z")
        series = self.call([
            "billing", "v1alpha1", "spot-price", "list-series",
            "--aggregation-granularity", "granularity_hour_1",
            "--aggregation-method", "method_avg_price",
            "--filters-sku-ids", SPOT_H100, "--filters-start-time", start, "--all",
        ])["items"][0]["points"]  # fmt: skip
        return [(_time(p["timestamp"]), float(p["value"])) for p in series]

    def jobs(self) -> dict[str, dict[str, Any]]:
        """Every job with its hours and cost; a job still running counts up to now."""
        path = self.data / "spend.json"
        kept: dict[str, dict[str, Any]] = json.loads(path.read_text()) if path.is_file() else {}
        listed = self.call(["ai", "job", "list"])
        if listed.get("next_page_token"):
            raise RuntimeError("more jobs than one page; the total would be too low")
        fresh = [j for j in listed["items"] if j["metadata"]["id"] not in kept]
        if not fresh:
            return kept
        prices = self._prices()
        running: dict[str, dict[str, Any]] = {}
        for job in fresh:
            meta, status = job["metadata"], job["status"]
            made = _time(meta["created_at"])
            rate = next((v for at, v in prices if at >= made), prices[-1][1])
            if made < prices[0][0] - timedelta(hours=1):
                rate = OLDEST_PRICE
            finished = status.get("finished_at")
            hours = ((_time(finished) if finished else datetime.now(UTC)) - made).total_seconds()
            hours /= 3600
            if not finished and status["state"] == "CANCELLED":
                hours = CANCELLED_HOURS
            row = {"name": meta["name"], "created": str(made)[:19], "hours": round(hours, 4),
                   "price": rate, "usd": round(hours * rate, 4)}  # fmt: skip
            (kept if finished or status["state"] == "CANCELLED" else running)[meta["id"]] = row
        path.write_text(json.dumps(kept, indent=1))
        return {**kept, **running}

    def models(self) -> float:
        """Dollars of hosted model calls in every run so far."""
        total = float(self._limits().get("token_factory_before", 0.0))
        for journal in (self.data / "runs").glob("*/budget.jsonl"):
            run = journal.parent
            if (run / HOSTED).is_file() or any(run.match(old) for old in HOSTED_RUNS):
                rows = [json.loads(line) for line in journal.read_text().splitlines()]
                total += sum(r["amount"] for r in rows
                             if r["op"] == "commit" and r["resource"] == "llm_usd")  # fmt: skip
        return total

    def _limits(self) -> dict[str, float]:
        path = self.data / "spend-limits.json"
        if not path.is_file():
            raise BudgetRefusedError(f"write your spending ceilings in {path} first")
        found: dict[str, float] = json.loads(path.read_text())
        return found

    def check(self, minutes: float) -> dict[str, float]:
        """What is spent and left. Raises BudgetRefusedError if a job of `minutes` could cross a
        ceiling at the present price."""
        limits, now = self._limits(), self.price()
        gpu, models = sum(j["usd"] for j in self.jobs().values()), self.models()
        planned = minutes / 60 * now
        for name, spent in (("gpu", gpu + planned), ("token_factory", models),
                            ("total", gpu + models + planned)):  # fmt: skip
            if spent > limits[name]:
                raise BudgetRefusedError(
                    f"{name}: ${spent:.2f} would cross the ${limits[name]:.2f} ceiling"
                )
        left = limits["total"] - gpu - models - planned
        found = {"gpu": gpu, "token_factory": models, "planned": planned, "left": left}
        return {name: round(value, 2) for name, value in found.items()} | {"price": now}
