# Homework 3: Factory Scale Challenge

One illustration per order for 200 orders, from Module 3 of
[Production AI Agents for Generative Media](https://github.com/DataTalksClub/production-ai-agents-for-media-generation)
(MIT). The idea: each child watching a whale from a boat. The Vox Maris app does not use anything here.

| File | What it is |
|---|---|
| `make_orders.py` | Fills `wish`, `greeting` and `prompt` for the course's 200 kids and checks them with `load_kids` |
| `data/orders.csv` | The 200 orders it writes |
| `run.py` | Submits the Spot Jobs, interrupts one, resumes it, judges every picture, applies the limits, writes the summary |
| `summary.json` | The homework's summary template, filled in |
| `run-details.json` | Evidence: Job IDs, groups, snapshot check, costs, every verdict |
| `NOTES.md` | What was run and the results |
| `results.ipynb` | A replay of the run from its saved files: answers, resume proof, cost, every picture with its verdict, the judge's reasons. No GPU, no cost |
| `build_results_notebook.py` | Writes `results.ipynb` (`uv sync --group notebooks`, then nbconvert `--execute`) |
| `course/` | The course's helper files, copied unchanged (commit `a12fbe6`), in the course's folder layout |

```sh
uv sync
uv run python make_orders.py
# Nebius CLI profile for the project; S3 keys for the bucket (here an AWS profile named nebius);
# NEBIUS_API_KEY in course/02-multi-agent-media-workflows/code/.env for the judge
AWS_PROFILE=nebius uv run python run.py        # dry run: plan, estimate, account check
AWS_PROFILE=nebius uv run python run.py --go   # paid Spot Jobs
```
