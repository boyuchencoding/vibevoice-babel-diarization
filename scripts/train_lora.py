#!/usr/bin/env python
"""
LoRA fine-tuning of VibeVoice-ASR, one fold.

This is a launcher around VibeVoice's own finetuning-asr/lora_finetune.py (MIT License, Copyright (c) 2025
Microsoft, https://github.com/microsoft/VibeVoice, commit 1541f59). The upstream file is not copied here: it is
read from $VIBEVOICE_ROOT, changed in memory, and run. The changes are
  1) sdpa attention instead of flash-attn
  2) a memory-lean training forward: the loss is computed only on target positions, in checkpointed chunks
  3) one GPU per process under torchrun
  4) an optional validation set (--eval_data_dir; not used in the reported runs)
  5) wall time and peak GPU memory in the log
Every replacement asserts that the upstream text is present, so a different upstream version fails loudly.

Upstream already freezes the speech tokenizers and puts LoRA on q,k,v,o,gate,up,down of the Qwen2 decoder.
The recipe comes from configs/lora.json; the learning rate decays linearly to 0 (Trainer default).

    VIBEVOICE_ROOT=/path/to/VibeVoice torchrun --nproc_per_node=2 scripts/train_lora.py \\
        --config configs/lora.json --data_dir <dir with *.json + *.flac> --output_dir <dir>
Any other argument is passed on to the trainer and overrides the config.
"""
import json
import os
import sys
from pathlib import Path


def patch(s):
    """Return the upstream trainer source with the changes listed above."""
    def rep(old, new):
        nonlocal s
        assert s.count(old) >= 1, f"pattern not found in upstream lora_finetune.py: {old[:60]!r}"
        s = s.replace(old, new, 1)

    rep('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"')

    # 2) memory: the stock forward computes logits for EVERY position (audio + prompt + target,
    #    ~12k x 152k vocab), which OOMs on a 48 GB GPU. Compute the loss only on target positions,
    #    in checkpointed chunks. Same loss value, a fraction of the memory.
    rep('''logger = logging.getLogger(__name__)''', '''logger = logging.getLogger(__name__)

import torch.nn.functional as _F
from torch.utils.checkpoint import checkpoint as _ckpt
from transformers.modeling_outputs import CausalLMOutput as _Out
from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration as _VV

_orig_forward = _VV.forward


def _lean_forward(self, input_ids=None, attention_mask=None, labels=None, speech_tensors=None,
                  speech_masks=None, acoustic_input_mask=None, speech_semantic_tensors=None, **kw):
    if labels is None:  # generation / inference: unchanged
        return _orig_forward(self, input_ids=input_ids, attention_mask=attention_mask, speech_tensors=speech_tensors,
                             speech_masks=speech_masks, acoustic_input_mask=acoustic_input_mask,
                             speech_semantic_tensors=speech_semantic_tensors, **kw)
    emb = self.get_input_embeddings()(input_ids)
    if speech_tensors is not None and acoustic_input_mask is not None:
        feats = self.encode_speech(speech_tensors=speech_tensors, speech_masks=speech_masks,
                                   speech_semantic_tensors=speech_semantic_tensors)
        emb = emb.clone()
        emb[acoustic_input_mask] = feats.to(emb.dtype)
    out = self.model(input_ids=None, attention_mask=attention_mask, inputs_embeds=emb,
                     use_cache=False, return_dict=True)
    h = out.last_hidden_state[:, :-1, :]
    y = labels[:, 1:].to(h.device)
    keep = y != -100
    hs, ys = h[keep], y[keep]

    def _ce(hc, yc):
        return _F.cross_entropy(self.lm_head(hc).float(), yc, reduction="sum")

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, hs.shape[0], 1024):
        total = total + _ckpt(_ce, hs[i:i + 1024], ys[i:i + 1024], use_reentrant=False)
    return _Out(loss=total / keep.sum().clamp(min=1), logits=None)


_VV.forward = _lean_forward''')
    rep('''    use_customized_context: bool = field(''', '''    eval_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional directory with validation data (same format)"}
    )
    use_customized_context: bool = field(''')
    rep('''    # Set seed
    torch.manual_seed(training_args.seed)''', '''    # multi-GPU (torchrun): pin each process to its own GPU before the model is loaded
    import os as _os
    if "LOCAL_RANK" in _os.environ and torch.cuda.is_available():
        torch.cuda.set_device(int(_os.environ["LOCAL_RANK"]))

    # Set seed
    torch.manual_seed(training_args.seed)''')
    rep('''    # Create data collator''', '''    eval_dataset = None
    if data_args.eval_data_dir:
        eval_dataset = VibeVoiceASRDataset(
            data_dir=data_args.eval_data_dir,
            processor=processor,
            max_audio_length=data_args.max_audio_length,
            use_customized_context=data_args.use_customized_context,
        )
        logger.info(f"  Num eval samples = {len(eval_dataset)}")

    # Create data collator''')
    rep('''        train_dataset=train_dataset,
        data_collator=data_collator,''', '''        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,''')
    rep('''    train_result = trainer.train()''', '''    if eval_dataset is not None:
        logger.info(f"Eval before training: {trainer.evaluate()}")
    import time as _time
    _t0 = _time.time()
    train_result = trainer.train()
    logger.info(f"TRAIN_WALL_SECONDS {_time.time() - _t0:.0f}")
    if torch.cuda.is_available():
        logger.info(f"PEAK_GPU_GB {torch.cuda.max_memory_allocated() / 1e9:.1f}")
    if eval_dataset is not None:
        logger.info(f"Eval after training: {trainer.evaluate()}")''')

    return s


def main():
    argv = sys.argv[1:]
    cfg = {}
    if "--config" in argv:
        i = argv.index("--config")
        cfg = json.loads(Path(argv[i + 1]).read_text())
        del argv[i:i + 2]
    flags = []
    for k, v in cfg.items():
        if f"--{k}" not in argv:
            flags += [f"--{k}", str(v)]
    src = Path(os.environ["VIBEVOICE_ROOT"]) / "finetuning-asr" / "lora_finetune.py"
    sys.argv = [str(src)] + flags + argv
    # run inside this __main__ module: the argument dataclasses resolve their type hints there
    exec(compile(patch(src.read_text()), str(src), "exec"), globals())


if __name__ == "__main__":
    main()
