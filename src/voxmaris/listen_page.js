// The game rules of the listening page, kept apart from the page so they can be tested.
const NEEDS_NOTE = "Other";
const DECK = 3; // cards on screen per group at once

// A mark is {label, note, certainty, flag, state}. State is "done" (identified), "skip" (come
// back to it) or "noise" (the detector's box holds no sound, so it is not one to identify).
function state(mark) {
  return mark && ["done", "skip", "noise"].includes(mark.state) ? mark.state : "open";
}

// A sound can be identified with a real label; "Other" also needs a few words saying what it is.
function canIdentify(label, note) {
  const l = (label || "").trim();
  if (!l) return false;
  return l !== NEEDS_NOTE || (note || "").trim().length > 0;
}

// The next best sounds of a group still waiting: not identified, not skipped.
function deck(ids, marks, size = DECK) {
  return ids.filter((id) => state(marks[id]) === "open").slice(0, size);
}

function counts(ids, marks) {
  const c = { done: 0, skip: 0, noise: 0, open: 0 };
  ids.forEach((id) => (c[state(marks[id])] += 1));
  return c;
}

// What the recording needs next: nothing waiting means every found sound has an answer.
function finished(ids, marks) {
  const c = counts(ids, marks);
  return { open: c.open, skipped: c.skip, noise: c.noise, none_left: ids.length > 0 && c.open === 0 };
}

// Where second `t` of the analysed audio is in the original files: the file, the time in it, and
// the clock time (UTC) when the file's start is known. Mirrors voxmaris.originals.locate.
function locate(originals, t) {
  let s = null;
  for (const o of originals || []) if (o.start_s <= t + 1e-6) s = o;
  if (!s) return null;
  const offset = t - s.start_s + s.file_offset_s;
  const at = s.starts_at ? new Date(Date.parse(s.starts_at) + Math.round(offset * 1000)) : null;
  return { file: s.name, url: s.url, offset, at };
}

function csvRow(cells) {
  return cells.map((c) => '"' + String(c).replace(/"/g, '""') + '"').join(",");
}

if (typeof module !== "undefined") {
  module.exports = { state, canIdentify, deck, counts, finished, locate, csvRow };
}
