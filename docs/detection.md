# How sounds are found

Detection is plain signal processing in `src/voxmaris/detection.py`. Every setting is a constant or
derived from the sample rate, so nothing is tuned per recording. Naming comes later and is covered
by `sources.yaml`.

## 1. Chunks and two resolutions

The audio is processed in 10-minute chunks. Each chunk becomes a spectrogram twice:

| Scale | Pitch | Window at 48 kHz | Shortest sound |
|---|---|---|---|
| MAIN | 200 Hz to 95% of the top frequency | 43 ms, half hop | 0.15 s |
| LF | 10–200 Hz, audio reduced to ~1 kHz | 0.51 s | 1 s |

## 2. Background and patches

- **Background:** for each pitch row, the 20th percentile of its level over a sliding 3-minute
  window, every 30 s. Slow changes such as weather, distant ships or a chorus become part of it.
- **Excess:** a pixel's level minus the background, smoothed 3×3. Pixels more than 9 dB above count.
- **Patches:** small holes are closed, and each connected region becomes a patch, a box with its own
  start, end, low and high pitch and peak excess. Regions shorter than the scale's minimum are only
  counted ("too short to list").

## 3. A noise floor that calibrates itself

The detector runs once on synthetic coloured noise at the recording's sample rate. The loudest patch
pure noise makes, plus a margin (at least 12 dB), is the floor. Real patches below it are dropped.

## 4. Sounds

Patches on the same scale less than 0.3 s apart, with overlapping pitch (15% slack), merge into one
**sound**.

## 5. Clear sounds

A sound is **clear** only if it passes every check. Otherwise it keeps the first reason it failed:

| Check | Rule | Reason |
|---|---|---|
| Length | 0.4–30 s (MAIN), 1.5–60 s (LF) | wrong length |
| Peak | at least 20 dB above background | weak |
| Crowding | overlaps at most one other sound | overlapped |
| Steadiness | at least 85% of frames 10 dB above a local background | sparse |
| Strength | median at least 15 dB above it | faint |
| Distinctness | median at least 8 dB above the 2 s on either side | not distinct |

Clear sounds are then measured:

- **Robust measurements** (Cortopassi 2006): the 5%, 50% and 95% energy pitches, bandwidth, 90%
  duration and spectral entropy.
- **The pitch contour:** how far the line moves (octaves), how jagged it is, its tonal share, how
  often it turns, and the longest gap inside it (two sounds in one box).

## 6. Short bursts

A separate finder covers clicks and knocks:

- 12 log-spaced bands from 200 Hz, each against a 10-second background.
- Events of 20 ms–3 s that rise 10 dB, each band with its own noise floor.
- One knock that lights up neighbouring bands counts once.
- At most 300 per chunk.

## What a page shows

A listening page lists clear sounds and short bursts, grouped by centre pitch: low (below 250 Hz),
mid, and high (above 2 kHz). Named kinds come first. Within a group, clear sounds are shown longest
first and short bursts strongest first; a sound's number, and so its link, follows its place in the
recording. Sounds that failed the clear test are counted in the run's funnel (`summary.json`) but
not shown.

## Compared with Raven

Raven Pro is an interactive tool. An analyst sets a detector, such as the band-limited energy
detector, for one target: a band, a threshold and a duration. They then review its selections. Vox
Maris instead finds everything that stands out, with fixed settings. It names only what frozen rules
and pretrained models support, and leaves the rest to listeners. Answers download in Raven's
selection-table format, with `Begin File`, `File Offset (s)`, `Begin Date` and `Begin Clock Time`,
so they open in Raven against the original files.
