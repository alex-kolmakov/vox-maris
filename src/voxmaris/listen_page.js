// The game rules of the listening page, kept apart from the page so they can be tested.
const NEEDS_NOTE = "Other";
const DECK = 4; // cards on screen per group at once
const LEVELS = [
  [100, "Soundscape mapper"],
  [40, "Sound detective"],
  [15, "Hydrophone hand"],
  [5, "Ear in the water"],
  [0, "Just listening"],
];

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

// The share of the recording's real sounds identified: found sounds less the boxes marked as
// noise. It reads 100% only when every one is.
function share(done, total, noise = 0) {
  const real = total - noise;
  if (!real || !done) return { value: 0, text: "0%" };
  total = real;
  const v = (100 * done) / total;
  let text;
  if (done === total) text = "100%";
  else if (v < 0.01) text = "<0.01%";
  else if (v < 1) text = v.toFixed(2) + "%";
  else if (v < 10) text = v.toFixed(1) + "%";
  else text = Math.min(99, Math.floor(v)) + "%";
  return { value: v, text };
}

// Levels count sounds identified, so the first ones come quickly even in a huge recording.
function level(done) {
  return LEVELS.find(([floor]) => done >= floor)[1];
}

function nextLevel(done) {
  const higher = LEVELS.filter(([floor]) => floor > done).pop();
  return higher ? { name: higher[1], at: higher[0] } : null;
}

// What the recording needs next: nothing waiting means every found sound has an answer.
function finished(ids, marks) {
  const c = counts(ids, marks);
  return { open: c.open, skipped: c.skip, noise: c.noise, none_left: ids.length > 0 && c.open === 0 };
}

function csvRow(cells) {
  return cells.map((c) => '"' + String(c).replace(/"/g, '""') + '"').join(",");
}

if (typeof module !== "undefined") {
  module.exports = { state, canIdentify, deck, counts, share, level, nextLevel, finished, csvRow };
}
