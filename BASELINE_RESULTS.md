# Expanded quality-gate and NISQA comparison

Completed locally on 28 October 2026, in this order: expand the test set, run the
current quality gates on the whole set together, then run NISQA on **every** clip.
No gate filtering was applied before NISQA.

## Current tool refresh

The live tool now uses a fresh signal-gate-only run on all 200 clips:
**177 accepted, 8 rejected, 15 review**, under unchanged gate-v0.4.1.
Results are tracked in `results/quality_gates/runs/current_quality_gates_20261028/`.
It uses no cached speech-model predictions. The older combined-evidence results
below are retained as historical comparison evidence.

## Dataset

**200 unique WAVs, 53.58 minutes.** Original `clip_001`–`clip_047` files, hashes,
IDs and split assignments are unchanged. New clips are `clip_048`–`clip_200`.
The original manifests/review form are frozen in `datasets/original_47/`.

153 additions: 24 from the prior listening pool (eight prior second-voice positives,
16 controls), 16 historical warning challenges, eight naturally short recordings
(2–5 s), and 105 corpus-stratified random clips. Across the full set there are
12 corpus/group labels. See `dataset.json` for exact counts and seed.

This is a purposive challenge set, not a production prevalence sample. Historical
warnings were used to select some challenges; **new** gate/NISQA outcomes were not
used to choose the set. Audio is real and unchanged, without synthetic damage.
The assets are audio recordings, not videos. Existing top-level `accepted/` and
`rejected/` user folders were not modified.

## Results

| Evaluation | Selected/pass | Rejected | Review/warn | Execution errors |
| --- | ---: | ---: | ---: | ---: |
| Gate-v0.4.1, signal checks only | 177 | 8 | 15 | 0 |
| Gate-v0.4.1, including available hash-bound model evidence | 18 | 8 | 174 | 0 |
| NISQA v2, provisional acoustic decision policy | 47 | 64 | 89 | 0 |

Gate elapsed time: **48.9 s**. NISQA scoring elapsed time after imports: **90.5 s**.
Actual runtime/environment details are saved with the artifacts.

The eight gate rejections are the intentionally included short clips. Candidate
gate warnings are not hard rejections. Of the 174 combined warnings, many indicate
**unknown** evidence: language/intelligibility predictions were available for only
26 clips and second-voice predictions for 53; music evidence was unavailable for
all 200. These cached predictions were reused only when their historical audio
SHA-256 matched the current WAV. No new ASR, diarization or music inference was
performed, and transcript rules are not applicable without final annotations.
Gate pass means passing the checks run, not complete release certification.

Of 177 signal-gate passes, NISQA selected 43, reviewed 82 and rejected 52. NISQA
also selected three clips rejected by the duration gate, illustrating that its
quality score is not a replacement for duration compliance. Neither disagreement
establishes which method matches human usability; the labels are not human gold.

## NISQA policy and preprocessing

The official `nisqa.tar` predicts MOS, noisiness, discontinuity, coloration and
loudness. The experimental mapping is fixed: any six-second-window MOS below 2
rejects; all window MOS values at least 3 and mean at least 3.5 select; otherwise
review. These thresholds remain **uncalibrated**. Raw regression values are retained
without clamping. A high score does not establish Hindi fit, reliable word recovery,
one-speaker compliance or intact word boundaries.

Six-second analysis windows overlap by three seconds and cover each entire clip.
NISQA preprocessing explicitly resamples analysis inputs to 48 kHz to match its
20 kHz mel-filter range. Original 24 kHz WAVs are unchanged; resampling adds no real
bandwidth. This differs from the earlier 47-clip native-24-kHz exploratory run,
which emitted empty-mel-filter warnings. Do not compare those two runs as identical
preprocessing. No such warnings occurred in this run.

## Files and classified audio

Portable, committed score evidence:

```text
baselines/expanded_200_v1/
  comparison.csv           # gate + signal-only gate + NISQA decision per clip
  summary.json             # counts, corpus distribution, cross-tabulation
  gate_results.jsonl       # every gate measurement and scope
  gate_summary.json
  gate_evidence.jsonl      # frozen hash-bound cached detector predictions
  nisqa_results.jsonl      # every window score and per-original decision
  nisqa_summary.json
  nisqa_policy.json
  nisqa_environment.json
```

The locally executed runs additionally contain unchanged classified WAV copies:

```text
results/quality_gates/runs/expanded_200_v1/{selected,rejected,review}/
results/nisqa/runs/expanded_200_v1/{selected,rejected,review,errors}/
```

WAV result copies and execution paths are ignored by Git to avoid storing the
same audio three times. Every original is included once in `audio/`, so a clone
plus the committed decision tables contains all inputs and score evidence.
`runtime/quality_gates_expanded.log` and `runtime/nisqa_expanded.log` preserve
local execution logs; they are not committed.

## Reproduce on CPU

For a new standalone host with Python 3.10 or 3.11:

```bash
python3 -m venv .venv-baselines
.venv-baselines/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv-baselines/bin/python -m pip install -r requirements/baselines.txt
git clone https://github.com/gabrielmittag/NISQA.git vendor/NISQA
git -C vendor/NISQA checkout fe84f0f252abec382b24367d5b22498a7ce34dbb
.venv-baselines/bin/python scripts/run_quality_gates.py --evidence baselines/expanded_200_v1/gate_evidence.jsonl --run-name recheck_200
.venv-baselines/bin/python scripts/run_nisqa.py --gate-run recheck_200 --run-name recheck_200
.venv-baselines/bin/python scripts/verify_baselines.py --run-name recheck_200
```

Skip cloning if `vendor/NISQA` already exists at that revision. The actual recorded
run used the existing local CPU Torch 2.14.1 environment with isolated Numba/LLVM
compatibility dependencies; version differences can introduce numerical differences.
The frozen gate implementation and thresholds are in `gate_source/`, with file
hashes in `gate_source/SNAPSHOT.json`. Its eight modules are copied unchanged from
the newest locally executed gate-v0.4.1 snapshot. DC offset is not a gate.

To reproduce the **sampling** itself, the original Minhaj source workspace and
local corpus stores are needed; they are not needed to run the bundled 200 WAVs:

```bash
python3 scripts/expand_set.py --data-root /path/to/minhaj_data --source-workspace /path/to/Minhaj
```

NISQA code is MIT; pretrained weights are CC BY-NC-SA 4.0. The source/checkpoint
identity is recorded in `nisqa_environment.json`; no weights are redistributed in
this repository. The two A100 specialist tests remain separate and unrun here.
