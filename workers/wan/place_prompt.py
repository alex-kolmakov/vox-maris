"""Write the one-clip dive prompt from coordinates alone, with a local LM Studio model.

The model gets only latitude and longitude. It must say what it knows about the place (ocean, what
the surface is like, habitat, depth), then write the prompt. Everything it says about the place is
the model's own knowledge and can be wrong: a person checks the text before anything is rendered.

usage: python place_prompt.py <lat> <lon> [model]
"""

from __future__ import annotations

import json
import sys
import urllib.request

URL = "http://localhost:1234/v1/chat/completions"

SYSTEM = """You write prompts for a text-to-video model (Wan 2.2). The user gives only a latitude and
longitude of an underwater microphone. From your own knowledge, work out what is there, then write
ONE video prompt for a single continuous camera movement with no cuts:
orbit view of Earth with continents visible -> slowly closing in on that exact place on the globe
(not a coastline: the place itself, which may be open sea, a reef, a bay or an ice-covered sea) ->
down through the atmosphere to the surface there -> through the surface, turning over smoothly so the
camera looks UP at the underside of the surface -> sinking very slowly, always looking up.

Rules:
- Name the ocean/sea and the large-scale geography seen from space, correct for these coordinates.
- Describe the surface there as it really is (open swell, calm shallows, pack ice, and so on).
  If you are unsure, say so in "uncertain" and keep the description generic.
- Estimate the water depth at the point. The light while sinking MUST match depth and place:
  0-30 m clear tropical: bright turquoise, rays, caustics; 30-100 m: blue, rays fading; 100-200 m:
  deep blue to dark navy; 200-1000 m: twilight fading to pitch black, no surface visible below about
  600 m; under sea ice: much darker at every depth. Light fades gradually through the motion.
- Show seabed or reef only if it would really be lit at that depth. Otherwise say no seabed.
- Camera, in this order, written as plain description:
  1. Approach the sea from above, slow and steady, looking down.
  2. Crossing the surface must be calm and clean: the surface is a smooth sheet and the camera
     slips through it with NO splash, foam, bubbles, droplets, crown ripples or breaking water.
     Never write "plunge", "dive", "crash", "break through", "burst" or "enter with a splash".
  3. Just under the surface, within about one second, the camera makes ONE smooth half-turn and
     settles pointing STRAIGHT UP, exactly vertical, at the zenith. The surface is then seen
     head-on, a flat bright plane filling the frame, never an angled or oblique view.
  4. For the rest of the clip the camera stays pointed straight up and moves straight down along
     the vertical axis at a constant slow speed. Depth must be visible: the surface gets smaller,
     farther and dimmer, its light rays narrow, and the colour darkens. No further tilting.
  5. No shake, no falling, no tumbling.
- Write the prompt as flowing description, subject first, no lists, no brackets, under 230 words.

The negative prompt must always include: splash, foam, bubbles, water droplets, crown ripples,
impact, breaking water, angled view, oblique view, tilting, white blobs, camera shake.

Answer with JSON only, no markdown fence:
{"knowledge": "...", "uncertain": "...", "depth_m_estimate": 0, "prompt": "...", "negative": "..."}"""


def ask(lat: float, lon: float, model: str) -> dict:
    body = {
        "model": model,
        "temperature": 0.4,
        "max_tokens": 16000,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Latitude {lat}, longitude {lon}. /no_think"},
        ],
    }
    request = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:  # noqa: S310 - constant local URL
        text = json.load(response)["choices"][0]["message"]["content"]
    text = text.split("</think>")[-1].strip().removeprefix("```json").removesuffix("```").strip()
    return json.loads(text)


if __name__ == "__main__":
    lat, lon = float(sys.argv[1]), float(sys.argv[2])
    model = sys.argv[3] if len(sys.argv) > 3 else "qwen/qwen3.8-27b"
    print(json.dumps(ask(lat, lon, model), indent=1, ensure_ascii=False))
