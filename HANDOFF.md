# Handoff: run both audio judges on one A100 80 GB

## Objective

Run the released **SQ-LLM** and **SALMONN-SQA** fine-tunes on the same 200 WAVs.
For each model, copy accepted clips into `selected/` and justified rejects into
`rejected/`. Preserve uncertainty in `review/` and execution failures in `errors/`.
Save exact responses, structured evidence, checkpoint versions and a comparison.

## Current state

- All 200 source WAVs are bundled, hash-verified and ready.
- Runtime prompt, separate environment setup, pinned downloads and batch runners
  are included. No path into the original Minhaj checkout is required.
- CPU unit tests and input checks passed. GPU inference has **not** been run.
- The expanded set has additionally completed local quality-gate and NISQA baselines;
  see BASELINE_RESULTS.md. Do not confuse those with SQ-LLM/SALMONN judgments.
- Large weights are **not bundled in Git**: download them on the GPU host using
  step 3. This also retrieves SALMONN's exact upstream inference code and notices.
- No GPU instance has been rented by these scripts. Run the models sequentially.

## 1. Clone and check the machine

```bash
git clone https://github.com/yashashwanidixit/audio-judge-tests.git
cd audio-judge-tests
nvidia-smi
df -h .
free -h
python3 scripts/preflight.py --inputs-only
```

Expected: A100 with 80 GB VRAM (not a small MIG partition), approximately 100 GB
free disk for environments/checkpoints/cache, preferably 64 GB host RAM. Audio
preflight must report **200 unique clips, 53.58 minutes** with no hash error.
Use your authenticated GitHub account for this private repository.

## 2. Install the two environments

```bash
bash scripts/setup.sh both
```

Expected: `.venv-sq_llm/` and `.venv-salmonn_sqa/`; both import checks print their
Torch/Transformers versions and detect the GPU. The script uses Python 3.10 and
installs compatible CUDA wheels. Never merge the environments or replace
SALMONN's old Transformers version with SQ-LLM's version.

If the driver is too old for CUDA 12.4, use a GPU image/host with a compatible
driver. A pip package cannot update the host NVIDIA driver.

## 3. Download all required model artifacts

```bash
.venv-sq_llm/bin/python scripts/download_models.py --model both
```

Expected: populated directories `models/sq_llm`, `salmonn_sqa`, `vicuna`, `whisper`,
`bert`, `beats`; `models/downloads.json` records source revisions and the BEATs
hash. `vendor/SALMONN` is checked out at the pinned commit. Downloads may be
rerun safely to finish interrupted transfers; they do not run inference.

The official BEATs URL returned 403 during preparation; the automatic checksum-
verified mirror fallback is documented in README.md. If network access to both
sources fails, supply the matching checkpoint explicitly:

```bash
.venv-sq_llm/bin/python scripts/download_models.py --model salmonn_sqa --beats-file /path/to/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt
```

For Hugging Face authentication errors, configure a valid token in the environment
without committing it. Do not replace missing specialized weights with a generic
model; report the blocked download instead.

## 4. Preflight and one-clip smoke tests

```bash
.venv-sq_llm/bin/python scripts/preflight.py --model sq_llm
.venv-salmonn_sqa/bin/python scripts/preflight.py --model salmonn_sqa
bash scripts/run_all.sh smoke
```

Expected: one processed original per model in `results/<model>/runs/smoke/`.
Status must show `recorded: 1`, no inference errors and at least one valid JSON
window. A genuine model REVIEW is acceptable; all-malformed responses are not a
successful smoke test. `run_all.sh smoke` performs this format check automatically.

Read each `raw/*.txt` and `records/clip_001.json`. Confirm the **fine-tuned** model
loaded, the input is audio, evidence refers to the clip, and no silent audio
truncation or missing SQA components were reported. Check actual peak GPU memory.
Do not spend time on the full batch while a smoke test fails.

To retry the same smoke run after an environment fix:

```bash
.venv-sq_llm/bin/python scripts/run.py --model sq_llm --limit 1 --run-name smoke --resume
.venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --limit 1 --run-name smoke --resume
python3 scripts/report.py --run-name smoke --require-valid
```

Resume retains completed reviews too. If a completed malformed response needs
regeneration, choose a fresh run name such as `smoke2` rather than altering history.
Use the same new name for both models when generating a comparison.

## 5. Full run — sequentially, all 200 clips

If you already have a 47-clip run named `full`, preserve it and use a new name:

```bash
.venv-sq_llm/bin/python scripts/run.py --model sq_llm --run-name expanded200
.venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --run-name expanded200
python3 scripts/report.py --run-name expanded200
```

Do not resume a 47-clip run against the changed 200-clip input manifest. For a
fresh clone with no prior `full` run, the standard commands below are sufficient.

```bash
bash scripts/run_all.sh full
```

This runs SQ-LLM first, releases its process/GPU memory, then runs SALMONN-SQA.
You can instead run each model explicitly:

```bash
.venv-sq_llm/bin/python scripts/run.py --model sq_llm --run-name full
.venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --run-name full
python3 scripts/report.py --run-name full
```

After an interruption, use the corresponding command with `--resume`. Already
completed clips are skipped; inference errors are retried. Resume refuses changed
prompts, inputs, pinned model versions, windowing or generation settings. Use a
new run name for an actual experiment change.

## 6. Expected outputs and acceptance check

For **each** model:

```text
results/sq_llm/runs/full/selected/*.wav
results/sq_llm/runs/full/rejected/*.wav
results/salmonn_sqa/runs/full/selected/*.wav
results/salmonn_sqa/runs/full/rejected/*.wav
```

Each run also has `review/`, `errors/`, `raw/`, `records/`, `results.jsonl`,
`status.json`, `run.json`, and `environment.json`. The WAVs in decision folders
must match the originals byte for byte. Selection counts are unknown until run.

```bash
python3 scripts/report.py --run-name full
```

Expected: **200 recorded originals per model**, zero pending and ideally zero
inference errors; selected + rejected + review + errors equals 200. The report
verifies hashes and exclusive folder membership, then writes:

- `results/comparison_full.csv`: the two decisions side by side for every clip.
- `results/summary_full.json`: counts, pending clips and JSON-format failures.

If review is high, inspect `format_failure_windows` versus genuine uncertainty.
A model returning invalid JSON for every clip has not demonstrated useful
judgment, even if every request completed. Do not relabel those responses as
rejections to fill the requested folder. Empty selected/rejected folders may be
legitimate, but must be explained by the recorded outputs.

## 7. Collect and return the results

```bash
tar -czf audio-judge-results.tar.gz results/ models/downloads.json runtime/
```

Return that archive, the repository commit id (`git rev-parse HEAD`), any failed
setup/download logs, and a short report with per-model counts, total runtime,
peak GPU memory, malformed-response count, and notable disagreements. Do not
include credentials, multi-GB weight caches or Python environments.

Keep `audio/` unchanged. Do not alter production gates or label these decisions
as human gold. Human Hindi listening review is still required to measure accuracy.
