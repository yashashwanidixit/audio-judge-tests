# Smoke-test findings: SQ-LLM and SALMONN-SQA on the A100 host

Date: 2026-10-28. Host: `racn115`, NVIDIA A100 80 GB PCIe (GPU 1 used; GPU 0 belonged to another user).

**Status: the smoke test does not pass yet.** Neither model produces a verdict that
the pipeline should trust. The full 47-clip run has not been started.

## Summary

- The SQ-LLM audio path works. With real speech it identifies Hindi and produces a
  Hindi word; with silence it says "No speech detected."
- Both failures so far came from the output protocol, not the loaders. The checkpoints
  were trained on their own output formats (free text in `<think>/<answer>` for SQ-LLM,
  MOS-style scores and descriptions for SALMONN-SQA). Our rubric asks for a strict JSON
  object, which neither model was trained to produce.
- Under the JSON protocol, SQ-LLM still reports `audio_access: false` even though it
  hears the audio when asked a plain question. This looks like a learned output
  default rather than a perception failure, and it needs a decision on protocol.

## Environment

| Item | Finding | Change |
| --- | --- | --- |
| SQ-LLM transformers | `4.51.3` has no `Qwen2_5OmniForConditionalGeneration`; the loaders import it | Pinned `transformers==4.52.4` in `requirements/sq_llm.txt` |
| SALMONN venv | `accelerate==0.20.3` imports `pkg_resources`, which uv venvs do not provide | Needs `setuptools==68.2.2` (installed by hand; not yet in requirements) |
| `setup.sh` on a CPU login node | Its final `preflight --imports-only` requires CUDA, so the script aborts before the SALMONN env | Not changed. Run the SALMONN steps by hand on login nodes |
| OpenBLAS on login node | Thread creation fails (`RLIMIT_NPROC`), so imports hang | Use `OPENBLAS_NUM_THREADS=4` |
| `git` on `racn115` | Not installed; `preflight.py` shells out to `git` for the SALMONN revision check | Not changed. The vendor revision (`a58bba79…`) was verified on the login node |
| `sbatch --mem` on this cluster | Rejected ("Memory specification can not be satisfied") | Removed from `scripts/smoke_gpu.sbatch` |

Verified: the SQ-LLM processor expands a 20 s window into 500 audio tokens; the SALMONN
checkpoint loads 233 keys with no unexpected keys. The 1019 "missing" SALMONN keys are
base-model components (Whisper encoder, Vicuna layers) loaded from their own sources.

## Smoke-test history (clip_001, one window)

| Run | Prompt / protocol | SQ-LLM | SALMONN-SQA |
| --- | --- | --- | --- |
| `smoke` | Original rubric prompt | 0 valid; `clip_00c`, `audio_access: false` | 0 valid; output `<s> True</s>` |
| `smoke2` | Strict JSON format block (`prompts/judge.txt`) | 0 valid; wrong clip id `clip_00c` | 1 valid JSON, but `reason` copied the placeholder text; routed `review` |
| `smoke3` | + "Set the JSON clip_id value to exactly …" in context | 0 valid; `clip_00c` again, misspelled key | Stopped (old protocol) |
| `smoke4` | + fixed prefix `{"clip_id": "clip_001", "decision": "` written by code | 1 valid, but `audio_access: false` → `review` (`audio_unavailable`) | 0 valid; `decision` was `" accept"` (leading space), rejected by the parser |

Read this table as "what each protocol produced," not as evidence of model quality.
The smoke test passes only when every model has at least one valid JSON window and no
inference errors (HANDOFF.md section 4).

## Root causes and fixes

1. **Wrong clip id (SQ-LLM).** The model copied the placeholder pattern rather than the
   stated id. Fix: the answer now starts with the id written by code
   (`scripts/run.py`, `scripts/loaders.py`). Verified in `smoke4`.
2. **Template text copied as content (SALMONN).** `reason` came back as "short observed
   evidence". The format block shows shape only; the model copies it. Not fixed yet.
   Check on more clips before trusting any SALMONN judgment.
3. **`apply_chat_template` returns a list in this processor.** The first prefix change
   crashed with `TypeError`. Fixed in `scripts/loaders.py`; `smoke4` SQ-LLM re-run with
   `--resume` produced a valid window.
4. **Leading space in the verdict (SALMONN).** `"decision": " accept"` fails the strict
   parser. Not fixed yet. Planned fix: strip whitespace after the prefix in the SALMONN
   loader.
5. **SQ-LLM `audio_access: false` under the JSON protocol.** Not fixed. The model hears
   audio in plain-question mode but reports no access in JSON mode. This needs a decision:
   keep the JSON protocol and report `audio_access` as a finding, or change the protocol
   for SQ-LLM.

## Protocol and code changes in this branch

- `prompts/judge.txt`: explicit output format block and shape-only skeleton.
- `scripts/run.py`: explicit clip id in context; fixed JSON prefix passed to the loaders;
  `context_version='clip-id-v3-prefix'` recorded in `run.json` so runs with different
  protocols cannot be resumed into each other.
- `scripts/loaders.py`: `infer(path, prompt, max_tokens, prefix='')` for both models; list
  handling for the SQ-LLM chat template; SALMONN leading `<s>` removed before prefixing.
- `scripts/smoke_gpu.sbatch`: smoke-test batch script (no `--mem`).
- `requirements/sq_llm.txt`: `transformers==4.52.4`.

Run outputs (`results/`, `runtime/`, `models/`, `vendor/`) are gitignored and are not
part of this branch. `results/salmonn_sqa/runs/full_v1_stopped` holds a partial
old-protocol run kept for reference.

## Open issues and next steps

1. Fix the SALMONN leading-space verdict and re-run `smoke4` for SALMONN.
2. Decide the SQ-LLM protocol: keep JSON and report `audio_access` as-is, or change the
   protocol for SQ-LLM only (this changes what is compared).
3. Check SALMONN on several clips for templated `reason` text before any full run.
4. Access to `racn115` ended when the job that granted it finished ("no active jobs on
   this node"). A new GPU allocation is needed before further GPU runs.

## Reproduce

```bash
# login node
cd ~/audio-judge-tests
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv-sq_llm/bin/python scripts/preflight.py --inputs-only

# GPU node (same repo; home is shared)
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-sq_llm/bin/python scripts/run.py --model sq_llm --limit 1 --run-name smokeN
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-salmonn_sqa/bin/python scripts/run.py --model salmonn_sqa --limit 1 --run-name smokeN
```

Use a new run name whenever the prompt or context changes; `--resume` refuses changed
protocol settings.
