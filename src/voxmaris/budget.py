"""Reserve before spending, settle after. Backed by an append-only journal."""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping

from voxmaris.contracts import BudgetEntry, Resource
from voxmaris.errors import BudgetRefusedError

_EPSILON = 1e-9


def _check_amount(amount: float) -> None:
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"invalid budget amount: {amount}")


class Budget:
    """Caps per resource.

    On replay a reservation with no settlement counts as fully spent: the process died
    holding it and may have spent it. Failing safe costs a few cents of headroom.
    """

    def __init__(
        self,
        caps: Mapping[Resource, float],
        *,
        replay: Iterable[BudgetEntry] = (),
        sink: Callable[[BudgetEntry], None] = lambda _entry: None,
    ) -> None:
        self._caps = dict(caps)
        self._sink = sink
        self._lock = threading.Lock()
        self._spent: dict[Resource, float] = dict.fromkeys(self._caps, 0.0)
        self._open: dict[str, BudgetEntry] = {}
        for entry in replay:
            self._apply(entry)
        for orphan in list(self._open.values()):
            self._record(orphan.model_copy(update={"op": "orphan"}))

    def _apply(self, entry: BudgetEntry) -> None:
        if entry.op == "reserve":
            self._open[entry.reservation_id] = entry
            return
        self._open.pop(entry.reservation_id, None)
        if entry.op in ("commit", "orphan"):
            self._spent[entry.resource] += entry.amount

    def _record(self, entry: BudgetEntry) -> None:
        self._sink(entry)
        self._apply(entry)

    def spent(self, resource: Resource) -> float:
        return self._spent[resource]

    def reserve(self, resource: Resource, amount: float, label: str = "") -> str:
        """Hold `amount` against the cap before work starts; refuse if it would not fit."""
        _check_amount(amount)
        with self._lock:
            held = sum(e.amount for e in self._open.values() if e.resource is resource)
            if self._spent[resource] + held + amount > self._caps[resource] + _EPSILON:
                raise BudgetRefusedError(
                    f"{resource} budget refused {amount:g} for {label or 'unlabelled'}: "
                    f"spent {self._spent[resource]:g}, held {held:g}, "
                    f"cap {self._caps[resource]:g}"
                )
            reservation_id = uuid.uuid4().hex
            self._record(
                BudgetEntry(
                    op="reserve",
                    resource=resource,
                    reservation_id=reservation_id,
                    amount=amount,
                    label=label,
                )
            )
            return reservation_id

    def _settle(self, reservation_id: str, op: str, amount: float | None) -> float:
        with self._lock:
            held = self._open.get(reservation_id)
            if held is None:
                raise ValueError(f"unknown or settled reservation: {reservation_id}")
            final = held.amount if amount is None else amount
            self._record(held.model_copy(update={"op": op, "amount": final}))
            return final

    def commit(self, reservation_id: str, actual: float | None = None) -> float:
        """Record what was really spent, which may exceed the hold. Defaults to the hold."""
        if actual is not None:
            _check_amount(actual)
        return self._settle(reservation_id, "commit", actual)

    def release(self, reservation_id: str) -> None:
        """Give back a reservation unused, e.g. when the call failed before costing anything."""
        self._settle(reservation_id, "release", 0.0)
