# The teaser

A teaser is a vertical video of 35–55 seconds (1080×1920) made from a finished analysis:

```sh
voxmaris teaser <data folder>/runs/<id> --id <id>-teaser --format vertical --background <clip.mp4> --agent <profile> --page-url <link>
```

`--agent none` uses the template script. Without `--background` it makes a clip on this computer
with Wan 2.2, which needs its own environment (`workers/wan/requirements.lock`) and takes long.

In the app this runs as the teaser job after analysis, when the recording asks for one.

## What it shows

1. **The sound.** It opens on the recording's main sound, drawn as it plays: the longest clear call
   whose pitch moves, of at least 1 s and 150 Hz. Without one, it opens on the busiest seconds. Over
   it, one line: how dark the water is at that depth, "…can sound like this."
2. **Where.** A globe closes in on the site, with coordinates, depth and date on screen, then fades
   back into the water.
3. **What was found.** The total, said once, then one sentence per kind of sound, each followed by
   examples of it. Unrecognised sounds are chosen to look unlike the named ones and unlike each
   other.
4. **The link** to the listening page.

## Script and voice

- **The script:** a language model writes it from facts in the plan. Code then checks it: word
  budgets, no hedging in the opening line, no repeated phrases, no claims beyond the evidence, no
  place named twice. A script that fails is rewritten, and after too many tries a template is used.
- **The voice:** Kokoro (`bf_emma`) reads it, and Whisper listens back to confirm every line is
  heard as written.
- **Provenance:** a teaser records the commit that made it, so images built from uncommitted code
  make no teasers.

## Background

The water behind the screens is a looping ROV-style clip, chosen without making a new one:

1. the clip made for this place (within 5 km, same depth style), else
2. the standard clip for the depth, else
3. none, and the teaser job says how to make one.

See [backgrounds.md](backgrounds.md).
