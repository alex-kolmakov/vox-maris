"""Prompts for the AI dive prelude: space -> sea surface -> down through the water, looking up.

Pure Python, no model needed. Turns one recording's metadata into a chain of image-to-video
requests for generate.py (Wan 2.2 TI2V-5B). Each clip starts from the last frame of the one before,
so the light and the scene stay continuous.

The one rule that matters: the light in every prompt comes from a physical light model of the real
depth, never from taste. 14 m on a reef is bright turquoise; 900 m is almost black; 500 m under
94% sea ice is darker still. The compose step also dims the frames by the same model, as a backstop
when the generator draws a scene brighter than the depth allows.

usage: python -I prompts.py <meta.json> <profile> <out_dir>     (profile: coral_reef|deep_slope|under_ice)
Writes <out_dir>/shot_*.json (generate.py requests) and plan.json (the depth/light table).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Camera language shared by every shot. Slow, steady, one motion at a time: Wan turns "falling"
# or "diving" into shaking, speed ramps and tumbling, so the prompt only ever says glide.
STEADY = (
    "smooth steady camera, slow constant speed, stabilised gimbal, no shake, no jitter, "
    "no sudden acceleration, calm and quiet, documentary nature film, natural colour"
)
NEGATIVE = (
    "camera shake, handheld, shaky, jitter, fast motion, falling, plunging, crash, splash, "
    "spinning, rotating, tumbling, dutch angle, whip pan, speed ramp, zoom burst, flicker, "
    "text, watermark, logo, subtitles, people, divers, boat, submarine, cartoon, illustration, "
    "oversaturated, neon, bright sunlight underwater at depth, fisheye distortion, morphing"
)


@dataclass(frozen=True)
class Water:
    """How light behaves in this water. kd: diffuse attenuation of blue light, 1/m."""

    kd: float
    surface_transmission: float = 1.0  # share of daylight getting through the surface (ice: low)
    tint: str = "blue"


@dataclass(frozen=True)
class Profile:
    name: str
    water: Water
    from_above: str  # what the sea looks like from the air at this place
    entry: str  # how the camera gets under the surface here
    at_surface: str  # the first metres, seen from inside
    seabed: str  # what stays visible, and when (empty if nothing can be seen)
    seabed_visible_to_m: float  # deepest depth at which the seabed is still seen
    particles: str
    extra_negative: str = ""
    notes: list[str] = field(default_factory=list)


PROFILES = {
    "coral_reef": Profile(
        name="shallow tropical coral reef",
        water=Water(kd=0.06, tint="turquoise"),
        from_above=(
            "calm shallow turquoise sea, patches of coral reef and pale sand visible through the "
            "clear water, gentle ripples, far low green islands on the horizon"
        ),
        entry="glides down through the sea surface",
        at_surface=(
            "bright turquoise water, dancing sunlight caustics, soft shafts of light, "
            "the silver mirror of the surface above"
        ),
        seabed=(
            "coral heads, sea fans and pale sand below, schools of small reef fish far off, "
            "the reef stays softly visible at the edge of the frame"
        ),
        seabed_visible_to_m=40.0,
        particles="fine drifting plankton in warm sunlit water",
        extra_negative="dark water, murky, black, ice, snow",
    ),
    "deep_slope": Profile(
        name="deep continental slope in the open Pacific",
        water=Water(kd=0.045, tint="deep blue"),
        from_above="open dark blue Pacific water under a soft sky, long low swell, coast far away",
        entry="glides down through the sea surface",
        at_surface="clear blue water, soft rays fading into the blue, the bright wavy surface above",
        seabed="",  # at 900 m nothing of the seabed can be lit; do not show it
        seabed_visible_to_m=0.0,
        particles="slow-falling marine snow, drifting specks of organic matter",
        extra_negative="coral, reef, sunny shallow water, seabed, sand, bright turquoise",
    ),
    "under_ice": Profile(
        name="Arctic sea under pack ice",
        # ~94% ice cover: little light through the surface, and what gets through is blue-white
        water=Water(kd=0.05, surface_transmission=0.12, tint="cold blue-white"),
        from_above=(
            "Arctic pack ice, white floes with dark narrow cracks of open water, flat pale light, "
            "no land in view"
        ),
        entry="glides down through a narrow dark crack of open water between the ice floes",
        at_surface=(
            "cold clear blue water under a thick white ice ceiling, glowing pale blue where the "
            "light comes through the ice, blue-green ridges and keels of ice hanging down"
        ),
        seabed="",
        seabed_visible_to_m=0.0,
        particles="sparse fine particles, very still cold water",
        extra_negative="coral, tropical, warm colours, sun, fish, polar bear, penguin, seal",
    ),
}


def light_fraction(water: Water, depth_m: float) -> float:
    """Share of surface light left at depth (Beer-Lambert on blue light)."""
    return water.surface_transmission * math.exp(-water.kd * max(depth_m, 0.0))


def light_words(fraction: float, tint: str) -> str:
    """Words for the light, from its strength, in log steps. About 1% of surface light is the
    bottom of the sunlit zone; the eye gives out near 1e-7 (a dim glow above, nothing else);
    below about 1e-10 the surface is gone and only the dark is left."""
    if fraction > 0.35:
        return f"bright, sunlit, saturated {tint} water, strong shafts of light"
    if fraction > 0.10:
        return f"clear {tint} water, softer light, shafts fading, still plenty of daylight"
    if fraction > 0.01:
        return f"deep {tint} water, muted dim light, no shafts, colours dropping out to blue"
    if fraction > 1e-4:
        return (
            f"twilight: dark navy water, a clearly visible {tint} glow above, "
            "the surroundings falling into shadow"
        )
    if fraction > 1e-7:
        return (
            f"deep twilight: almost black water, only a small faint dim {tint} glow far above, "
            "everything else in darkness"
        )
    return (
        "pitch-dark water, no surface visible, no daylight at all, only a barely lit deep navy "
        "tone, a few tiny faint glints of marine snow"
    )


def waypoints(depth_m: float) -> list[float]:
    """Depths the descent passes through. Shallow sites need one up-looking clip, deep ones two."""
    return [0.0, depth_m] if depth_m <= 40 else [0.0, depth_m * 0.35, depth_m]


def plan(profile_key: str, meta: dict) -> dict:
    p = PROFILES[profile_key]
    depth = float(meta["depth_m"])
    table = [
        {
            "depth_m": round(d),
            "light_fraction": round(light_fraction(p.water, d), 5),
            "light": light_words(light_fraction(p.water, d), p.water.tint),
        }
        for d in waypoints(depth)
    ]
    return {"profile": p.name, "depth_m": depth, "waypoints": table}


def clip(
    prompt: str,
    negative: str,
    out: str,
    seed: int,
    image: str | None = None,
    frames: int = 49,
) -> dict:
    request = {
        "prompt": prompt,
        "negative": negative,
        "width": 832,
        "height": 480,
        "frames": frames,  # 4k+1; 49 frames is about 2 s at 24 fps, 121 about 5 s
        "steps": 30,
        "guidance": 5.0,
        "seed": seed,
        "out": out,
    }
    if image:
        request["image"] = image
    return request


def shots(profile_key: str, meta: dict, out_dir: str, seed: int = 7) -> list[dict]:
    """The chained requests. Shot 1 has no image (text only; or the globe prelude's last frame),
    each later shot takes the previous shot's last frame as `image` (fill in after it runs)."""
    p = PROFILES[profile_key]
    place = meta.get("place", "the sea")
    negative = f"{NEGATIVE}, {p.extra_negative}".strip(", ")
    marks = plan(profile_key, meta)["waypoints"]
    out = []

    out.append(
        clip(
            f"Aerial view of {place}: {p.from_above}. The camera slowly and steadily descends "
            f"straight toward the sea surface, looking down, wide shot. {STEADY}.",
            negative,
            f"{out_dir}/shot_1_approach",
            seed,
        )
    )
    out.append(
        clip(
            f"The camera {p.entry} and slowly sinks under the water, "
            f"the view gradually tilting from looking down to looking up. {p.at_surface}. "
            f"{p.particles}. {marks[0]['light']}. {STEADY}.",
            negative,
            f"{out_dir}/shot_2_entry",
            seed + 1,
        )
    )
    for i, mark in enumerate(marks[1:], start=3):
        seen = mark["depth_m"] <= p.seabed_visible_to_m and p.seabed
        scene = (
            f"Underwater, looking up toward the surface at about {mark['depth_m']} metres deep, "
            f"the camera keeps sinking slowly and smoothly. {mark['light']}. {p.particles}. "
            + (f"{p.seabed}. " if seen else "No seabed in view. ")
            + f"{STEADY}."
        )
        out.append(
            clip(scene, negative, f"{out_dir}/shot_{i}_looking_up_{mark['depth_m']}m", seed + i)
        )
    return out


def main() -> None:
    meta = json.loads(Path(sys.argv[1]).read_text())
    key, out_dir = sys.argv[2], Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps(plan(key, meta), indent=1))
    for index, request in enumerate(shots(key, meta, str(out_dir)), start=1):
        (out_dir / f"shot_{index}.json").write_text(json.dumps(request, indent=1))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
