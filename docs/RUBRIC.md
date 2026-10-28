# Proposed rubric and evaluation plan

Historical design note for the original 47-clip pilot. The current set has 200
clips; see `../dataset.json` and `../BASELINE_RESULTS.md` for the expansion and
completed baseline runs. Original pilot counts below describe the frozen subset.

This is a pilot policy, not an empirically optimal threshold set. Optimization needs
fresh human labels and a stated cost for losing useful clips versus accepting bad
ones. No production gate policy is changed by this folder.

## What to ask the listener

| Dimension | Representation | Why it matters |
| --- | --- | --- |
| Intelligibility | Anchored 0–4, higher better | Can annotators recover spoken words without guessing? |
| Second speech | Categorical + evidence interval + heard fragment | Even one intelligible word from another person violates the project's listening rule. |
| Noise masking | Anchored 0–4, higher worse | Keeps noisy but usable field/phone speech. |
| Music masking | Same 0–4 scale | Separates instrumental background from lyrics/word masking. |
| Distortion/dropouts | Anchored 0–4, higher worse | Detects missing or damaged speech despite good average level. |
| Boundary damage | Anchored 0–4, higher worse | Distinguishes a cut word from an incomplete sentence. |
| Language fit | Categorical with abstention | Hindi/Hindustani and English code-switching are expected. |
| Uncertain critical content | Flag + evidence | A masked “नहीं” or one digit can matter despite otherwise clear speech. |

Do not optimize aesthetic naturalness or MOS as the main selection target. Do not
reject disfluencies, accents or telephone bandwidth. Do not ask an LLM to invent
physical measurements. SNR is only a sampling aid here, not a listening gold label.
Do not combine scores by a weighted mean; failure of the single-speaker rule is
not compensated by higher clarity.

## Ground truth before comparing models

Use `human_review.csv`, the audio and PROMPT.md's anchors. Have two Hindi-speaking
reviewers independently listen; adjudicate disagreements and material uncertainties.
Bind each label to the supplied SHA-256. Existing second-voice labels are useful
provisional expectations, but are not fresh, hash-bound gold decisions. A historical
`second_voice=no` does not prove full usability. Preserve this distinction.

The 47 files include 12 unique human-second-voice positives, five annotated background
sound cases, ten single-voice control candidates, ten low-SNR challenges and ten
near-threshold examples. All 47 audio hashes are distinct. Which are
obvious versus subtle must be labeled by listening; detector misses alone do not
establish perceptual subtlety. Noise-unusable and music-positive classes are not
human-confirmed in this set. Add verified examples before claiming coverage of them.

Keep `reviewer_manifest.jsonl` and `gate_snapshot.jsonl` away from model input.
Use dev only for prompt changes and freeze the prompt before heldout runs. Split
assignment groups source recordings, not individual intervals. Speaker IDs are
not consistently available: this is not guaranteed speaker-disjoint evaluation.
With only 12 dev examples, expand the set for a deployment-quality calibration.

## What to measure

Treat human REJECT as the positive class. Report counts and denominators as well
as rates; show review separately rather than converting it to accept or reject.

- **Bad-clip escape rate:** human rejects receiving model ACCEPT / all human rejects.
  A missed second speaker belongs here. Report separately by failure type.
- **Good-clip loss rate:** human accepts receiving model REJECT / all human accepts.
  Report a separate noisy-but-usable subgroup to catch cleanliness bias.
- **Rejection precision:** human rejects / all model rejects (report human-review
  cases separately). This measures whether automatic discards are justified.
- **Review rate and automatic coverage:** model REVIEW / all clips, and model
  ACCEPT-or-REJECT / all clips. Include invalid/failed requests as review failures,
  not as successful judgments. Review-everything has no useful automatic coverage.
- **Secondary-speech detection:** precision/recall of `intelligible_words` on
  adjudicated speaker labels, independent of the overall verdict. Report missed
  short acknowledgments and sequential turns separately when enough examples exist.
- **Repeat stability:** repeat the frozen run three times on the same files;
  report verdict flips and critical-issue omissions. Fix model/version/settings.
- **Practical cost:** actual cost per audio hour, latency, GPU memory/runtime for
  local models, JSON validity, unsupported dimensions and request failures.

Use a three-way confusion matrix. Compute classification metrics only on adjudicated
labels; never treat blank labels as accepts. Bootstrap intervals by source recording
when the set is large enough, and acknowledge wide uncertainty in this small pilot.
Inspect error counts by corpus, accent/condition and clip length. This deliberately
enriched set cannot estimate production rejection prevalence or overall cost savings.

Select operating rules on dev by minimizing bad-clip escapes and good-clip loss
while keeping review workload feasible; test once on heldout. No universal “MOS > 3”
or self-reported “confidence > 0.9” rule is justified. Add a random, independently
labeled production sample before rollout. Run single-clip audio-only judgments first;
optional transcript-assisted checks are a separate experiment to avoid text bias.
