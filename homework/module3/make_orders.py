"""Write data/orders.csv: one whale-watching illustration order per child in the course's kids.csv.

Each row keeps the course's id, name, age and wishlist and adds the three text fields the
Module 1 worker needs: wish, greeting and prompt. The whale and the place cycle by row, so the
200 pictures are varied and every picture can be checked against the same short brief.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE1 = HERE / "course" / "01-consistent-media-generation-on-serverless-gpus" / "code"
sys.path.insert(0, str(MODULE1))

from batch_inference import load_kids  # noqa: E402

KIDS = HERE / "data" / "kids.csv"
ORDERS = HERE / "data" / "orders.csv"

# (whale, what it is doing): the whale must be large and plainly visible.
WHALES = [
    ("humpback whale", "breaching high out of the water in a big splash"),
    ("orca", "surfacing with its tall black dorsal fin and white eye patch"),
    ("blue whale", "blowing a tall spout of mist beside the boat"),
    ("sperm whale", "lifting its wide tail fluke as it dives"),
    ("gray whale", "spyhopping, its head raised straight up out of the water"),
    ("humpback whale mother and calf", "swimming side by side at the surface"),
    ("beluga whale", "rising gently at the surface, white and smiling"),
    ("fin whale", "gliding along the surface with a long sleek back"),
]
PLACES = [
    "the calm blue Atlantic near volcanic islands at sunrise",
    "a cold Arctic fjord with floating icebergs",
    "a misty green coastline with kelp in the water",
    "warm turquoise tropical water under a bright sky",
    "a golden sea at sunset with seabirds overhead",
]


# Version 2 of the prompt, used for every order not drawn before 15:20 UTC on 21 Dec.
# The judge failed almost every v1 picture: the "watercolour" style made Sana add an artist's
# signature in a corner (read as lettering), and a "breaching" humpback became only a splash.
V2_ACTIONS = {
    "humpback whale": "leaping out of the water, its whole body visible above the splash",
}
# Orders drawn with prompt v1: the 5 saved by g1 before the interruption and all of g2.
V1_IDS = {f"k{n:02d}" for n in range(1, 6)} | {f"k{n:02d}" for n in range(51, 101)}


def scene(index: int) -> tuple[str, str, str]:
    """The whale, its action and the place for the order at this row index."""
    whale, action = WHALES[index % len(WHALES)]
    place = PLACES[(index // len(WHALES)) % len(PLACES)]
    return whale, action, place


def child_pose(age: int) -> str:
    """Toddlers sit on a parent's lap so the picture stays believable."""
    if age <= 3:
        return "a toddler sitting on a parent's lap at the rail of a small wooden boat"
    return f"a {age}-year-old child leaning on the rail of a small wooden boat"


def order(row: dict[str, str], index: int) -> dict[str, str]:
    """The full worker row for one child."""
    whale, action, place = scene(index)
    name, age = row["name"], int(row["age"])
    return {
        **row,
        "wish": (
            f"Dear {name}, at {age} the whole ocean is waiting for you. "
            f"Today a {whale} came to say hello in {place}."
        ),
        "greeting": f"Look, {name}! A {whale} came to say hello.",
        "prompt": prompt_v1(row, index) if row["id"] in V1_IDS else prompt_v2(row, index),
    }


def prompt_v1(row: dict[str, str], index: int) -> str:
    """The first prompt: watercolour style."""
    whale, action, place = scene(index)
    return (
        "A warm children's storybook illustration, wide shot. "
        f"In the foreground, {child_pose(int(row['age']))}, seen from the side, "
        f"pointing with delight at a {whale} {action}. "
        f"The setting is {place}. The child and the whale are both clearly visible. "
        "Soft watercolour textures, gentle light, vibrant ocean colours. "
        "No text, no letters, no signatures, no logos, no brand names."
    )


def prompt_v2(row: dict[str, str], index: int) -> str:
    """The second prompt: clean digital style, unsigned, the whole whale in view."""
    whale, action, place = scene(index)
    action = V2_ACTIONS.get(whale, action)
    return (
        "A children's storybook illustration in a clean, flat digital style with smooth shapes "
        "and bright colours, wide shot. "
        f"In the foreground, {child_pose(int(row['age']))}, seen from the side, "
        f"pointing at a {whale} {action}. "
        f"The setting is {place}. The child and the whole whale are both large and clearly "
        "visible. Unsigned artwork with plain, clean corners. No text, no letters, no logos."
    )


def brief(row: dict[str, str], index: int) -> str:
    """The judge's checklist for this order, in the homework's format.

    It asks for a whale, not the exact species: Sana cannot reliably tell a sperm whale from
    a humpback, and the homework's own brief checks only the main subject.
    """
    return (
        f"Storybook scene: {row['prompt']}\n"
        "Must show: a visible child watching a whale from a boat; the whale clearly visible.\n"
        "Must not show: lettering or logos."
    )


def main() -> None:
    with KIDS.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    orders = [order(row, i) for i, row in enumerate(rows)]
    with ORDERS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(orders[0]))
        writer.writeheader()
        writer.writerows(orders)
    checked = load_kids(len(orders), ORDERS)  # the worker's own validation
    print(f"{len(checked)} orders written to {ORDERS.relative_to(HERE)} and checked with load_kids")


if __name__ == "__main__":
    main()
