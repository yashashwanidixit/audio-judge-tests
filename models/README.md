# Local checkpoint directory

Run `.venv-sq_llm/bin/python scripts/download_models.py --model both` on the GPU
host. The script downloads the exact revisions in `../models.lock.json` into:

```text
models/sq_llm/
models/salmonn_sqa/finetuned_SALMONN_7B.pth
models/vicuna/
models/whisper/
models/bert/config.json
models/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt
models/downloads.json
```

These multi-GB artifacts are ignored by Git. They are not needed on the preparation
CPU machine, and must be downloaded before the A100 run. No generic model is used
as a substitute for a missing fine-tuned checkpoint. See THIRD_PARTY.md for terms.
