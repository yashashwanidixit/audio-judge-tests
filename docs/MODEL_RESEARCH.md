# Specialized audio judges — researched 27 October 2026

For this task, compare **SQ-LLM** and **SALMONN-SQA** against the Gemini baseline.
Use NISQA or personalized DNSMOS as an independent numeric baseline. These are
candidates, not proven Hindi gate replacements. None of the inspected sources
establishes reliable one-speaker Hindi clip acceptance under our exact policy.
No model was installed, downloaded or run for this research.

| Model | Task-specific training and available artifact | Fit and limitation for us |
| --- | --- | --- |
| **SQ-LLM / SpeechLLM-as-Judges** | Qwen2.5-Omni-based speech-quality judge, instruction tuning plus reward optimization; descriptive single-clip assessment, comparison, suggestions, deepfake detection. Released [checkpoint](https://huggingface.co/Hui519/speechllm-as-judge-qwen25omni/tree/main), about 22.4 GB of repository files (not a VRAM estimate). | First explanatory specialist to test. SpeechEval covers English, Chinese, Japanese and French; Hindi/code-switch reliability and second-speaker compliance remain unproven. Use its own task template. [Code](https://github.com/NKU-HLT/SpeechLLM-as-Judges), [paper](https://arxiv.org/html/2510.14664v1). |
| **SALMONN-7B, speech_quality_assessment fine-tune** | Official task-specific checkpoint release; uses BVCC, NISQA, SOMOS and VoxSim data. Requires 16 kHz input. [Official branch and checkpoint link](https://github.com/bytedance/SALMONN/tree/speech_quality_assessment). | Second explanatory specialist. Use this fine-tune rather than generic SALMONN. Quality/speaker similarity training does not establish reliable detection of a brief second voice or Hindi intelligibility. Create transient 16 kHz model inputs; preserve 24 kHz originals. |
| **SpeechJudge-GRM** | Qwen2.5-Omni-7B fine-tuned with SFT and GRPO on human speech preferences. Released [RMSnow/SpeechJudge-GRM](https://huggingface.co/RMSnow/SpeechJudge-GRM). | Primarily a pairwise **TTS naturalness** judge taking two audios plus target text, not our single-recording filter. Card tags English/Chinese and CC-BY-NC-4.0. Useful secondary research comparator, lower priority here. [Official inference code](https://github.com/AmphionTeam/SpeechJudge). |
| **SpeechQualityLLM** | Audio encoder + LoRA-tuned LLaMA; trained on NISQA question/answer templates for MOS, noisiness, coloration, discontinuity and loudness. Code and checkpoint-download instructions provided. [Official repository](https://github.com/Monjur-Mahathir/Speech-Quality-LLM). | Relevant descriptive degradation scorer. Check no-reference checkpoint availability separately; a clean reference is unavailable in our data. No verified Hindi or multi-speaker acceptance evidence found. |
| **NISQA v2** (not an LLM) | Released `nisqa.tar` predicts overall quality, noisiness, coloration, discontinuity and loudness for transmitted speech. [Official code and weights](https://github.com/gabrielmittag/NISQA). | Strong task match for acoustic degradation baseline; use transmitted-speech weights, not NISQA-TTS. Does not supply our language/speaker-policy judgment. A low quality score need not make field speech unusable. |
| **DNSMOS / personalized DNSMOS** (not an LLM) | Released noise-suppression perceptual quality estimators. Official local script supports personalized scoring (`-p`), which penalizes interfering speakers. [Official instructions](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/README.md). | Useful numeric comparison for interference; penalty is not proof of second-speaker words and not a verbatim-intelligibility label. Calibrate on Hindi examples. |
| **TorchAudio SQUIM objective** (not an LLM) | Pretrained estimator of STOI, PESQ and SI-SDR without matched clean reference. [Official tutorial](https://docs.pytorch.org/audio/2.8/tutorials/squim_tutorial.html). | Auxiliary intelligibility/degradation proxy. These are predictions of metrics, not measured reference-based scores or human Hindi judgments. |

## Practical order

1. Complete blind human labels, then run the same audio-only rubric on Gemini and
   SQ-LLM. Retain raw responses and exact model revisions. Do not assume arbitrary
   JSON/prompt instructions work as well as SQ-LLM's trained assessment format.
2. Compare SALMONN-SQA and numeric NISQA/pDNSMOS. For fixed-output scorers, assess
   only supported dimensions and calibrate any decision conversion on dev.
3. Choose by bad-clip escapes, good-clip losses, review workload and operating cost,
   not paper MOS correlation alone. A two-speaker recording can sound excellent.
4. If speaker misses persist, evaluate a dedicated overlap/diarization model as
   another evidence source. Existing local DiariZen misses are already represented
   in this test; diarization output is not listening gold.

The task-specific training is a reason to benchmark these models, not evidence they
outperform Gemini on our recordings. Research focused on official repositories,
released model cards and papers. Kado discovery failed and supplied no results.
