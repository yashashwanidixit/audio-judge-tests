"""Adapters around the official model implementations, with local checkpoint paths."""
import json
from pathlib import Path
import sys
from common import ROOT


def load_sq_llm():
    import torch
    import soundfile as sf
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    location = ROOT / 'models/sq_llm'
    processor = Qwen2_5OmniProcessor.from_pretrained(location, local_files_only=True)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        location, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        enable_audio_output=False, local_files_only=True)
    model.eval()

    def infer(path, prompt, max_tokens, prefix=''):
        audio, sr = sf.read(path, dtype='float32')
        if sr != 16000:
            raise ValueError('SQ-LLM input must be 16 kHz')
        messages = [{'role': 'user', 'content': [{'type': 'audio', 'audio': str(path)}, {'type': 'text', 'text': prompt}]}]
        # The prefix is fixed schema text (opening JSON keys with the known clip id); the model writes the rest.
        template = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        template = (template[0] if isinstance(template, list) else template) + prefix
        encoded = processor(text=template, audio=[audio], sampling_rate=16000, return_tensors='pt', padding=True)
        # Preserve integer token ids/masks; cast floating audio features only.
        encoded = {key: value.to(device='cuda:0', dtype=model.dtype if value.is_floating_point() else value.dtype)
                   for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(**encoded, return_audio=False, do_sample=False, max_new_tokens=max_tokens)
        if isinstance(output, tuple):
            output = output[0]
        text = processor.batch_decode(output[:, encoded['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        return prefix + text

    return infer


def load_salmonn():
    import torch
    from transformers import WhisperFeatureExtractor
    from omegaconf import OmegaConf
    vendor = ROOT / 'vendor/SALMONN'
    sys.path.insert(0, str(vendor))
    from models.salmonn import SALMONN
    from models.Qformer import BertConfig, BertLMHeadModel
    from utils import prepare_one_sample

    # Upstream obtains only a BERT config online. Use the pinned local copy instead.
    def local_qformer(cls, num_query_token, speech_width, num_hidden_layers=2):
        config = BertConfig.from_pretrained(ROOT / 'models/bert', local_files_only=True)
        config.num_hidden_layers = num_hidden_layers
        config.encoder_width = speech_width
        config.add_cross_attention = True
        config.cross_attention_freq = 1
        config.query_length = num_query_token
        qformer = BertLMHeadModel(config=config)
        tokens = torch.nn.Parameter(torch.zeros(1, num_query_token, config.hidden_size))
        tokens.data.normal_(mean=0, std=config.initializer_range)
        return qformer, tokens
    SALMONN.init_speech_Qformer = classmethod(local_qformer)
    cfg = OmegaConf.create(dict(
        llama_path=str(ROOT / 'models/vicuna'), whisper_path=str(ROOT / 'models/whisper'),
        beats_path=str(ROOT / 'models/beats/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt'),
        ckpt='', lora=True, lora_rank=8, lora_alpha=32, lora_dropout=.1,
        use_speech_Qformer=True, num_speech_query_token=1, window_level_Qformer=True,
        second_per_window=.333333, second_stride=.333333,
        multi_prompt=True, prompt_path='', prompt_template='USER: {}\nASSISTANT:',
        low_resource=False, max_txt_len=300))
    model = SALMONN.from_config(cfg)
    checkpoint_path = ROOT / 'models/salmonn_sqa/finetuned_SALMONN_7B.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if not isinstance(checkpoint, dict) or 'model' not in checkpoint:
        raise RuntimeError('SQA checkpoint is not the expected upstream model-state format')
    state = checkpoint['model']
    current_keys = set(model.state_dict())
    for prefix in ['speech_Qformer.', 'speech_llama_proj.']:
        if not any(key.startswith(prefix) and key in current_keys for key in state):
            raise RuntimeError('Missing expected SQA component: ' + prefix)
    loaded = model.load_state_dict(state, strict=False)
    if loaded.unexpected_keys:
        raise RuntimeError('Unexpected SQA checkpoint keys; refusing an unverified partial load: ' + str(loaded.unexpected_keys[:10]))
    (ROOT / 'runtime').mkdir(exist_ok=True)
    (ROOT / 'runtime/salmonn_load.json').write_text(json.dumps(dict(
        checkpoint=str(checkpoint_path.relative_to(ROOT)), loaded_keys=len(state),
        missing_keys=loaded.missing_keys, unexpected_keys=loaded.unexpected_keys), indent=2))
    del checkpoint, state
    model = model.half().to('cuda:0').eval()
    processor = WhisperFeatureExtractor.from_pretrained(cfg.whisper_path, local_files_only=True)

    def infer(path, prompt, max_tokens, prefix=''):
        if len(model.llama_tokenizer.encode(prompt)) > 2000:
            raise ValueError('Prompt too long for the legacy SALMONN context budget; no silent truncation')
        sample = prepare_one_sample(str(path), processor)
        # The prefix is fixed schema text; the model continues it.
        wrapped = [cfg.prompt_template.format('<Speech><SpeechHere></Speech> ' + prompt) + prefix]
        generation = dict(max_new_tokens=max_tokens, num_beams=1, do_sample=False,
                          min_length=1, repetition_penalty=1., length_penalty=1.)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            continuation = model.generate(sample, generation, prompts=wrapped)[0]
        # The verdict token can start with a space after the prefix's closing quote; JSON does not need it.
        return prefix + continuation.removeprefix('<s>').removesuffix('</s>').lstrip()

    return infer
