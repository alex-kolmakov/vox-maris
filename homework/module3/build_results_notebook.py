# ruff: noqa: E501  (the long lines are notebook code inside strings)
"""Write results.ipynb: a replay of run hw3-whales-1 from the files the run saved. No GPU, no cost.

uv sync --group notebooks
uv run python build_results_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace results.ipynb
"""

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(
        "# Homework 3: 200 whale-watching orders on Spot H100 Jobs\n\n"
        "A replay of run `hw3-whales-1` from what `run.py` saved: the summary, the resume "
        "snapshot, the CSV each Job received and a copy of every picture with its verdict. "
        "Nothing here calls Nebius, so it costs nothing to run."
    ),
    code(
        "import collections\n"
        "import csv\n"
        "import json\n"
        "from pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Markdown, display\n"
        "from PIL import Image\n\n"
        "plt.rcParams['figure.dpi'] = 60  # keeps the saved notebook small\n"
        "summary = json.loads(Path('summary.json').read_text())\n"
        "details = json.loads(Path('run-details.json').read_text())\n"
        "RUN = next(Path('course/03-batch-media-generation-at-scale/code/runs').glob(\n"
        "    f\"*/*/{details['run_id']}\"))\n"
        "orders = {r['id']: r for r in csv.DictReader(open('data/orders.csv'))}\n"
        "verdicts = details['verdicts']\n"
        "groups = details['groups']\n"
        "print(RUN)"
    ),
    md("## The four answers"),
    code(
        "rows = [\n"
        "    ('Q1 minutes from first submission to the end', summary['actual_wall_min']),\n"
        "    ('Q2 most Spot Jobs at once', summary['peak_parallel_jobs']),\n"
        "    ('Q3 estimated cost, USD', summary['total_cost_usd']),\n"
        "    ('Q4 saved pictures drawn again', summary['regenerated_count']),\n"
        "    ('Orders with a complete picture', f\"{summary['completed_records']} of {summary['records']}\"),\n"
        "    ('Judge passes', f\"{summary['accepted_illustrations']} of {summary['reviewed_illustrations']}\"),\n"
        "    ('Outcome', summary['outcome']),\n"
        "]\n"
        "display(Markdown('| | |\\n|---|---|\\n' + '\\n'.join(f'| {a} | {b} |' for a, b in rows)))"
    ),
    md("## The Jobs"),
    code(
        "lines = ['| Group | Job | State | Orders | Pictures | PASS |', '|---|---|---|---:|---:|---:|']\n"
        "for label, job in details['jobs'].items():\n"
        "    ids = groups[label]\n"
        "    saved = [i for i in ids if verdicts.get(i) and (label != 'g1' or i in summary['completed_before_interruption'])]\n"
        "    passed = sum(verdicts[i] == 'PASS' for i in saved)\n"
        "    lines.append(f\"| {label} | `{job}` | {details['job_states'][label]} | {len(ids)} | {len(saved)} | {passed} |\")\n"
        "display(Markdown('\\n'.join(lines)))\n"
        "print('Not submitted:', [g for g in groups if g not in details['jobs']])"
    ),
    md(
        "## Interrupt and resume\n\n"
        "g1 ran the course's pausing worker. After 5 saved pictures the run cancelled it, "
        "fingerprinted the complete PNGs (`before-resume.json`) and gave the replacement only "
        "the missing orders. The replacement's own timing file says what it actually drew."
    ),
    code(
        "before = json.loads((RUN / 'before-resume.json').read_text())\n"
        "sent = [r['id'] for r in csv.DictReader(open(RUN / 'g1-resume.csv'))]\n"
        "drawn = set(summary['generated_on_resume'])\n"
        "print('Saved before the cancel:', sorted(before))\n"
        "print('Sent to the replacement:', len(sent), sent[0], '...', sent[-1])\n"
        "print('Drawn by the replacement:', len(drawn))\n"
        "print('Drawn twice:', sorted(drawn & set(before)) or 'none')\n"
        "print('Originals unchanged after recovery:', details['resume_check']['originals_unchanged'])\n"
        "for i, f in sorted(before.items()):\n"
        "    print(f\"  {i}  sha256 {f['sha256'][:16]}…  saved {f['last_modified'][11:19]} UTC\")"
    ),
    md("## Cost"),
    code(
        "c = details['cost']\n"
        "print(f\"GPU: {c['gpu_hours']} h × ${c['spot_usd_per_gpu_hour']}/h = ${c['gpu_usd']}\")\n"
        "print(f\"Judge: ${c['judge_usd']} at ${c['judge_price_per_m_tokens']['input_per_m']} / \"\n"
        "      f\"${c['judge_price_per_m_tokens']['output_per_m']} per million tokens\")\n"
        "print('Basis:', c['basis'])"
    ),
    md(
        "## The pictures\n\n"
        "Green border: the judge passed it. Red: `RETRY`. The 5 pictures of g1 and all of g2 "
        "used prompt v1 (watercolour); g1-resume and g3 used prompt v2 (clean digital)."
    ),
    code(
        "def picture(label, order_id):\n"
        "    return Image.open(RUN / 'reviews' / label / order_id / 'illustration.png')\n\n\n"
        "def gallery(label, ids, cols=10):\n"
        "    rows = -(-len(ids) // cols)\n"
        "    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.75))\n"
        "    for ax in axes.flat:\n"
        "        ax.axis('off')\n"
        "    for ax, i in zip(axes.flat, ids):\n"
        "        ax.imshow(picture(label, i).resize((200, 200)))\n"
        "        ok = verdicts[i] == 'PASS'\n"
        "        ax.add_patch(plt.Rectangle((0, 0), 199, 199, fill=False, lw=4,\n"
        "                                   ec='#2e9e5b' if ok else '#d1495b'))\n"
        "        ax.set_title(f\"{i} {orders[i]['name']}\", fontsize=7)\n"
        "    passed = sum(verdicts[i] == 'PASS' for i in ids)\n"
        "    fig.suptitle(f'{label}: {passed} of {len(ids)} passed', y=1.0)\n"
        "    plt.tight_layout()\n"
        "    plt.show()"
    ),
    code("gallery('g1', summary['completed_before_interruption'], cols=5)"),
    code("gallery('g1-resume', summary['generated_on_resume'])"),
    code("gallery('g2', groups['g2'])"),
    code("gallery('g3', groups['g3'])"),
    md("## Prompt v1 and v2, side by side"),
    code(
        "fig, axes = plt.subplots(1, 2, figsize=(12, 6))\n"
        "for ax, (label, i) in zip(axes, [('g2', 'k51'), ('g1-resume', 'k11')]):\n"
        "    ax.imshow(picture(label, i))\n"
        "    ax.axis('off')\n"
        '    ax.set_title(f"{label} {i}: {verdicts[i]}")\n'
        "plt.show()\n"
        "for i in ('k51', 'k11'):\n"
        "    print(i, '→', orders[i]['prompt'], '\\n')"
    ),
    md(
        "## Why the judge said RETRY\n\n"
        "Each review folder keeps a verdict per brief; the latest file is the brief this run "
        "used. Reasons are grouped by the first word that matches."
    ),
    code(
        "def latest_review(label, order_id):\n"
        "    files = sorted((RUN / 'reviews' / label / order_id).glob('*.json'),\n"
        "                   key=lambda p: p.stat().st_mtime)\n"
        "    return json.loads(files[-1].read_text())\n\n\n"
        "TOPICS = ['signature', 'text', 'species', 'beluga', 'dolphin', 'calf', 'spout', 'tail',\n"
        "          'visible', 'two children', 'year', 'rail', 'side', 'parent', 'setting', 'misty']\n"
        "counts = collections.Counter()\n"
        "examples = {}\n"
        "for label in details['jobs']:\n"
        "    ids = summary['completed_before_interruption'] if label == 'g1' else groups[label]\n"
        "    for i in ids:\n"
        "        if i not in verdicts:\n"
        "            continue\n"
        "        for reason in latest_review(label, i).get('reasons') or []:\n"
        "            topic = next((t for t in TOPICS if t in reason.lower()), 'other')\n"
        "            counts[topic] += 1\n"
        "            examples.setdefault(topic, f'{i}: {reason}')\n"
        "for topic, n in counts.most_common():\n"
        "    print(f'{n:4}  {topic:13} e.g. {examples[topic][:150]}')"
    ),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
Path("results.ipynb").write_text(nbf.writes(nb))
print("results.ipynb written")
