# Background clips

Teasers play over photorealistic underwater footage made with Wan 2.2 (TI2V-5B): ROV-style footage
that matches the recording's depth and place.

## Making clips

| Command | Where it runs | Use |
|---|---|---|
| `voxmaris produce` | Nebius GPU jobs | many recordings: a checked still, a clip that starts from it, and the teaser (see [production.md](production.md)) |
| `voxmaris teaser` | this machine (Apple silicon) | one recording: a clip of open water for its depth, unless `--background` names one. Needs an environment from `workers/wan/requirements.lock`, given with `--wan-python` |

## How a teaser in the app finds its clip

`backgrounds/places.json` maps a clip to its place, coordinates and depth; `voxmaris produce` adds the clip
of every teaser that passed its checks. The app looks there first, then falls back to the depth's
standard clip. Standard clips are named by their request (prompt, seed and size), so none is made twice.

## Depth styles

The prompt follows the depth: shallow and sunlit, dim blue, near-dark, or the deep sea, with ice only
in shallow polar water. When `voxmaris teaser` makes a clip that comes out nearly still, it is replaced by
the depth's standard prompt.
