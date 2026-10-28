# Hindi audio judge tests — SQ-LLM and SALMONN-SQA

Standalone experiment for **one NVIDIA A100 80 GB**, running the two models
**sequentially** on the same 200 real audio clips. Start with [HANDOFF.md](HANDOFF.md)
for the exact command sequence and expected results.

The repository includes the WAVs, hash manifest, prompts, inference/validation code,
separate dependency environments, and pinned checkpoint download scripts. Model
weights are downloaded to `models/` on the GPU host; multi-gigabyte weights are
not committed to Git. After downloading, inference uses local checkpoint paths.

## Quick start on the A100 host

Requirements: Linux x86_64, NVIDIA driver compatible with CUDA 12.4, Python 3 with
venv/pip, Git, internet for setup/downloads, roughly 100 GB free disk and preferably
64 GB host RAM. `setup.sh` installs Python 3.10 and isolated environments using uv.
CUDA wheels are installed per environment; no system CUDA toolkit compilation or
FlashAttention build is required. Confirm `nvidia-smi` shows the full 80 GB GPU.

```bash
git clone https://github.com/yashashwanidixit/audio-judge-tests.git
cd audio-judge-tests
python3 scripts/preflight.py --inputs-only
bash scripts/setup.sh both
.venv-sq_llm/bin/python scripts/download_models.py --model both
.venv-sq_llm/bin/python scripts/preflight.py --model sq_llm
.venv-salmonn_sqa/bin/python scripts/preflight.py --model salmonn_sqa
bash scripts/run_all.sh smoke
# Inspect smoke status/raw responses before proceeding:
bash scripts/run_all.sh full
```

The repository is private; clone using your authenticated GitHub account, or use
`gh repo clone yashashwanidixit/audio-judge-tests`. Downloading the public model
artifacts generally needs no token. If Hugging Face reports access/rate limits,
supply a valid token through the environment; never commit it.

## Selected and rejected folders for each model

You do not need to create folders manually; the runner creates them:

```text
results/
  sq_llm/runs/full/
    selected/       # original WAV copies accepted by the response-validated rubric
    rejected/       # original WAV copies rejected with supporting evidence
    review/         # uncertainty, inconsistent verdict, or malformed JSON
    errors/         # inference/preprocessing failure; not a model rejection
    raw/            # each 16 kHz audio window and exact model response
    records/        # one structured result per processed original clip
    results.jsonl   # consolidated, resumable results for the 200 originals
    status.json     # counts, pending ids, timing and JSON validity
    run.json        # prompt/input/checkpoint fingerprints and settings
    environment.json
  salmonn_sqa/runs/full/
    selected/
    rejected/
    review/
    errors/
    raw/
    records/
    results.jsonl
    status.json
    run.json
    environment.json
  comparison_full.csv
  summary_full.json
```

Smoke tests use separate `runs/smoke/` folders. Every processed original appears
in exactly one decision folder for that model. `selected + rejected + review +
errors = 200` after a full run. The counts themselves are **not predetermined**.
Original `audio/` files are never modified. Review/error clips are not hidden in
the rejected folder; they are not justified automatic discards.

## What the models judge

The compact runtime prompt is [prompts/judge.txt](prompts/judge.txt). It assesses
intelligibility, intelligible second-person speech, noise/music masking, distortion,
cut words, and Hindi/Hindi-English language fit. It protects ordinary noise,
accents, fillers and spontaneous speech. The detailed design is retained in
[docs/PROMPT.md](docs/PROMPT.md) and [docs/RUBRIC.md](docs/RUBRIC.md).

We validate JSON types, clip identity, timestamp ranges and verdict consistency.
An automatic second-speaker rejection needs a reported heard word and issue
evidence. These checks validate the response structure and consistency, **not the
truth of the model's listening judgment**. They do not replace human gold labels.

Long clips use overlapping 20-second windows with two seconds nominal overlap
(the final window may overlap more), covering every original sample. Both models
receive 16 kHz resampled windows. Internal window cuts are explicitly excluded
from cut-word judgments. SALMONN's official helper otherwise truncates at 30 s.
Any valid rejecting window rejects the clip; all windows must accept to select it;
uncertain/invalid responses go to review. Any inference failure goes to errors.

## Checkpoints and reproducibility

[models.lock.json](models.lock.json) pins:

- SQ-LLM: `Hui519/speechllm-as-judge-qwen25omni` (Qwen2.5-Omni fine-tune).
- SALMONN-SQA: `tsinghua-ee/Speech_Quality_Assessment/finetuned_SALMONN_7B.pth`.
- Dependencies: Vicuna-7B-v1.5, Whisper-large-v2, BERT config and BEATs cpt2.
- SALMONN inference code: exact upstream Git commit.

SALMONN's official Azure BEATs link returned HTTP 403 during preparation. The
downloader reports this and uses a pinned community mirror, verifying SHA-256
`e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c`.
The mirror hash agrees with a second public mirror; it was not independently
compared with the inaccessible official file. An existing checkpoint can be
supplied with `--beats-file PATH`; it must match that same hash. The selected SQA
weight variant is fixed; no generic SALMONN checkpoint is substituted.

The environments are deliberately separate: SQ-LLM uses CUDA 12.4 / Torch 2.6 /
Transformers 4.51; SALMONN uses its legacy CUDA 11.8 / Torch 2.0 / Transformers 4.28
stack. The A100 host driver must support both. Inference records actual package
versions and device information. Source changes and prompt changes require a new
run name rather than overwriting an experiment.

## Test set and limitations

200 unique WAVs, 53.58 minutes, 24 kHz mono PCM16. The original 47 challenge
clips are retained unchanged; their manifest is frozen in `datasets/original_47/`.
153 additions include eight prior second-voice positives, 16 listening controls,
16 historical warning challenges, eight naturally short clips (2–5 s), and 105
corpus-stratified random samples. Details are in `dataset.json`. These are not
200 gold-labeled accept/reject decisions. No confirmed music-positive or
unusable-noise class is claimed. Existing human review entries are preserved.

`docs/reference_annotations.jsonl` preserves selection provenance and provisional
prior labels for reviewers. It is never passed to a model. The original split assignments are retained; the expanded set has 69 dev and 131
heldout clips. This requested run processes all 200 with a fixed
prompt; it is not a heldout accuracy evaluation until independent gold labeling.

Local verification covers audio hashes, full window coverage, JSON validation,
routing and report integrity. **GPU inference and the complete CUDA environments
have not been executed on this CPU-only preparation machine.** A successful smoke
test on your A100 is required before claiming compatibility or reporting timings.
Neither specialist has established Hindi filtering reliability under this policy.

## Local baseline comparison

The expanded 200-clip set has been run through the frozen current `gate-v0.4.1`
signal gates, followed by NISQA on every clip. See `BASELINE_RESULTS.md` for counts,
limitations, and result locations. These are separate from the two specialist
runs above. Your existing top-level `accepted/` and `rejected/` folders are
preserved and are not baseline outputs.

Licenses differ between code, base models and fine-tuned weights. See
[THIRD_PARTY.md](THIRD_PARTY.md); distributing this private test repository does
not grant new rights to the model weights or source audio.

## Listen and compare model results

Private hosted page: [Open Clip Review](https://hindi-clip-review-200-20261028.epicpetal1025.chatgpt.site).

A browser review tool is also included in [web_review/](web_review/README.md):

```bash
python3 web_review/serve.py --port 8765
```

Open http://127.0.0.1:8765 to play each clip and compare Quality gates, NISQA,
Gemini, SQ-LLM and SALMONN-SQA. It includes search, status/source filters,
disagreements, per-model reasons and CSV export. Missing, review and error
statuses are preserved. The GitHub specialist runs and Gemini assignments
currently cover the original 47 recordings; other clips have no such result.
