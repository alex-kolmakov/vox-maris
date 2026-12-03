# Background clips

Teasers play over photorealistic underwater footage made with Wan 2.2 (TI2V-5B): ROV-style footage
whose water and life match the recording's depth and habitat.

## Making clips

| Command | Where it runs | Use |
|---|---|---|
| `voxmaris backgrounds` | this machine (Apple silicon) | one clip per finished run, with a page to compare them |
| `voxmaris nebius <recordings.json> --id <name>` | one Nebius GPU job (H100) | a clip for each of many recordings, with metrics |

`voxmaris nebius` validates the job first. Pass `--go` to submit it, which is billable. It writes a
biome per recording (distinct within the batch), submits one job, waits, fetches the clips, records
time and cost per clip, and builds a page of the results.

## How a teaser finds its clip

Clips are cached by their request (prompt, seed and size), so a clip is never made twice.
`backgrounds/places.json` maps each clip to its place, coordinates and depth. The teaser looks
there first, then falls back to the depth's standard clip.

## Depth styles

The prompt follows the depth: shallow and sunlit, dim blue, near-dark, or the deep sea, with ice only
in shallow polar water. A clip that comes out nearly still is replaced by the depth's standard
prompt.
