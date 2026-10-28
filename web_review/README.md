# Clip Review

Private hosted page: [https://hindi-clip-review-200-20261028.epicpetal1025.chatgpt.site](https://hindi-clip-review-200-20261028.epicpetal1025.chatgpt.site).

Play the 200 recordings and compare **Quality gates, NISQA, Gemini, SQ-LLM and
SALMONN-SQA** side by side. Search by clip/corpus, filter by source and decision,
isolate disagreements, open reasons/window evidence, change playback speed and
export the visible comparison as CSV. Only one recording plays at a time.

## Run locally

From the repository root, using only standard Python:

```bash
python3 web_review/serve.py --port 8765
```

Open **http://127.0.0.1:8765**. The Refresh button rescans local result files.
No GPU, model download or Python package installation is needed for this viewer.
The default server binds only to your machine. Stop it with Ctrl+C.

## Results currently included

| Source | Clips with results | Accepted | Rejected | Review |
| --- | ---: | ---: | ---: | ---: |
| Current quality gates | 200 | 177 | 8 | 15 |
| NISQA | 200 | 47 | 64 | 89 |
| Gemini | 47 | 41 | 6 | 0 |
| SQ-LLM | 47 | 0 | 0 | 47 |
| SALMONN-SQA | 47 | 7 | 0 | 40 |

The specialist data is imported from the GitHub `runs/full` results, not smoke
tests or the stopped intermediate run. Gemini's original 47 folder assignments
were confirmed by the user on 28 October 2026 and exported to
`results/gemini/runs/original_47_folder_import/results.jsonl` so a fresh clone
does not need duplicate accepted/rejected WAV folders.

The other 153 recordings have **No result** for Gemini and the specialists.
Missing results and reviews are not converted into rejections. The primary pill
shows the saved per-clip routing decision; details also show the raw per-window
model answer and why validation retained a review. NISQA labels remain provisional
acoustic-score decisions; a gate pass means passing checks that ran.

## Importing newer results

Place JSONL/JSON/CSV files in `results/<model>/`, with model names `sq_llm`,
`salmonn_sqa`, `gemini`, `nisqa`, or `quality_gates`. Standard names are
`results.jsonl`, `results.json`, `results.csv` or `decisions.csv` inside a run.
Direct `<model>_results.jsonl` files in the repository root also work.

Each row needs a `clip_id` and `decision` (`accept`, `reject`, or `review`). Include
`sha256` when available: mismatching identities are excluded. A result with only
a matching clip ID is explicitly marked as lacking a result hash in its details.
The importer prefers the broadest run and the most recent file on equal coverage.
Smoke/preflight outputs are excluded. It never infers missing model decisions.

Gemini's top-level folder attribution is recorded in `sources.json`; do not change
it to another model without confirming who produced those folders. Model-named
accepted/selected/rejected/review folder copies are checked against audio hashes.

## Static/private hosting

```bash
python3 web_review/build_data.py --static-dir /absolute/path/to/site/dist
```

This copies the HTML/CSS/JS, a sanitized result snapshot and the original WAVs.
The hosted snapshot must be rebuilt/redeployed when result files change; Refresh
on a static host reloads its current snapshot, not your laptop's filesystem.
Source paths displayed in the details are relative provenance, not public links
to the private GitHub repository. The dashboard has no external fonts or libraries.

## Verification

```bash
python3 -m unittest discover -s tests -v
node --check web_review/app.js
```

Browser QA covered real WAV loading/playback, single-player switching, search,
the model evidence drawer, decision filtering, pagination, disagreement filtering,
the actual GitHub/Gemini counts and a 390-pixel mobile layout without page overflow.

## Fresh current-gate run

The Current quality gates column is pinned to
`results/quality_gates/runs/current_quality_gates_20261028/results.jsonl`.
All 200 clips were rerun together under the unchanged gate-v0.4.1 executable
signal checks: 177 accepted, 8 rejected, 15 review. No cached ASR/diarization
evidence was injected into this run. Speech-language, speaker and music model
checks were not run. Click accepted/rejected/review counts in the source cards
to open that subset directly. Previous combined-evidence runs remain archived.
