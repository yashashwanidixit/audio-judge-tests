# Sources and license notes

This is a private experimental runner; it does not relicense model artifacts or
source recordings. Checkpoints are downloaded from their publishers/mirrors,
not redistributed as Git objects. The user authorized testing these artifacts;
no commercial or redistribution clearance is asserted.

| Artifact | Publisher/source | Observed terms |
| --- | --- | --- |
| SQ-LLM fine-tune | [Released checkpoint](https://huggingface.co/Hui519/speechllm-as-judge-qwen25omni), [authors' code](https://github.com/NKU-HLT/SpeechLLM-as-Judges) | No explicit fine-tune license/model card found during review. Qwen base terms do not establish the fine-tune's terms. |
| Qwen2.5-Omni base | [Model card](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | Apache-2.0 indicated by publisher. |
| SALMONN inference implementation | [Pinned source project](https://github.com/bytedance/SALMONN/tree/salmonn) | Apache-2.0; includes additional third-party notices retained by the cloned repository. |
| SALMONN-SQA weights | [Official release](https://huggingface.co/tsinghua-ee/Speech_Quality_Assessment) | Specific fine-tune has no explicit model card/license declaration; do not infer all dependencies are Apache. |
| Vicuna-7B-v1.5 | [Publisher card](https://huggingface.co/lmsys/vicuna-7b-v1.5) | Llama 2 Community License terms. |
| BEATs | [Microsoft project](https://github.com/microsoft/unilm/tree/master/beats) | Upstream implementation refers to its root license; inspect applicable checkpoint terms separately. |
| BEATs mirror fallback | [camenduru/beats](https://huggingface.co/camenduru/beats) | Community artifact mirror, not the original publisher; explicit source/version/hash recorded. |
| NISQA baseline | [Official repository](https://github.com/gabrielmittag/NISQA#paper-and-license) | MIT code; CC BY-NC-SA 4.0 pretrained weights, downloaded locally and not committed. |
| Audio clips | `docs/reference_annotations.jsonl` records corpus/source interval and hash | Existing local test copies; no new dataset license granted. This subset is a private evaluation bundle, not a generally cleared public dataset release. |

Keep upstream copyright/license notices. Do not publish this repository's audio or
weights as an independently licensed dataset/model release based on this file.
