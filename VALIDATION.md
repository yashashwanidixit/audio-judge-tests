# Preparation checks

Checked locally on 28 October 2026:

- 200 bundled WAVs match the source test manifest SHA-256 values; 24 kHz mono
  PCM16, 53.58 minutes total; original 47 IDs, hashes and splits preserved.
- Eleven CPU unit tests pass: noisy-but-clear preservation, evidence-backed second
  voice rejection, uncertain/inaccessible audio, inconsistent answers, duplicate
  and non-finite JSON, out-of-range timestamps, full-window audio coverage,
  incomplete-inference routing and input identities.
- All Python scripts parse and both shell entry points pass `bash -n`.
- Running on the CPU preparation host fails explicitly with zero judgments and
  one pending clip, rather than producing fabricated selected/rejected outputs.
- Hugging Face repository revisions were resolved from public API metadata and
  pinned. SQ-LLM's released config reports the expected Qwen2.5-Omni architecture.
- The official SALMONN BEATs Azure link was checked and returned HTTP 403. The
  documented fallback is pinned to a specific revision and published LFS SHA-256.

The expanded set completed gate-v0.4.1 and NISQA CPU evaluation on all 200 clips.
Classified output hashes, exclusive folder membership and full NISQA window
coverage were verified. See BASELINE_RESULTS.md for results and detector gaps.

Not yet validated: installation of the full specialist CUDA environments on the target host,
large specialist checkpoint downloads, GPU loading/generation, JSON compliance of the two
specialist fine-tunes, peak VRAM, runtime, or human agreement. Follow HANDOFF.md's
smoke test before the full run. There are no bundled GPU inference results.

Recheck CPU tests with:

```bash
python3 -m unittest discover -s tests -v
python3 scripts/preflight.py --inputs-only
bash -n scripts/setup.sh scripts/run_all.sh
```
