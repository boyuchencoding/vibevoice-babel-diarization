# Multilingual Speaker Diarization with VibeVoice-ASR on IARPA Babel

My part of the NYU DS-GA 1006 Capstone 2026 (team project on speaker diarization across the 25 IARPA Babel
languages). I adapted **Microsoft VibeVoice-ASR**, a speech LLM that writes "who spoke when, and what" as JSON
segments, into a diarization system and evaluated how well it generalizes to **languages it never saw in training**.

## Results

**Main finding: what the model is trained to write matters most.** Replacing every transcript with a single `[Speech]`
tag, so that fine-tuning only teaches *who spoke when*, cuts DER on unseen languages from 44.7 to 30.4 and removes the
gap between seen and unseen languages.

### Training target: text vs `[Speech]` (5-fold)

Mean of per-language DER (%), collar 0, team scorer. *Unseen*: each language scored by the one model that did not train
on it. *Seen*: mean over the four models that did.

| LoRA target | Unseen | Seen | Seen − unseen (95% CI) | Unseen, excl. Cantonese | Seen, excl. Cantonese |
|---|---:|---:|---:|---:|---:|
| *none (original model)* | 48.3 | – | – | 48.0 | – |
| Transcript text | 44.72 | 38.26 | −6.46 (−7.26 to −5.67) | 43.97 | 39.07 |
| **`[Speech]` tag** | **30.44** | **30.36** | −0.08 (−0.41 to +0.26) | **29.72** | **29.68** |

Same recipe, folds and decoding; only the segment text differs. The first three columns cover all 25 languages. The
last two leave out Cantonese, whose reference annotations are unreliable.

### Text target, per fold

These numbers are computed over all 25 languages, seen and unseen together, so they are not comparable with the table
above. DER (%) on the Babel conversational dev set (1,583 recordings, 25 languages), scored with the team's shared scorer.
Each fold fine-tunes on 4 language groups (20 languages) and holds out the 5th.

| System | Training | DER, collar 0 | DER, collar 0.25 s |
|---|---|---:|---:|
| VibeVoice-ASR, original | none | 48.48 | 46.22 |
| VibeVoice-ASR + LoRA, Fold 1 | G2–G5 (G1 held out) | 39.13 | 36.01 |
| VibeVoice-ASR + LoRA, Fold 2 | G1, G3–G5 (G2 held out) | 38.63 | 35.49 |
| VibeVoice-ASR + LoRA, Fold 3 | G1–G2, G4–G5 (G3 held out) | **37.71** | **34.55** |
| VibeVoice-ASR + LoRA, Fold 4 | G1–G3, G5 (G4 held out) | 39.84 | 36.73 |
| VibeVoice-ASR + LoRA, Fold 5 | G1–G4 (G5 held out) | 41.22 | 38.22 |
| *Reference: NeMo Sortformer 4spk-v1* | none | 41.51 | 38.49 |
| *Reference: pyannote community-1* | none | 41.35 | 38.48 |

- Adapting on ~980 h of Babel audio with the text target cut DER by **7–11 points** relative to the original
  model. Every fold is below the pretrained Sortformer and pyannote baselines, though Fold 5 only by 0.1–0.3 points.
- Changing how output segments become speech/silence (below) alone lowered the original model's DER by 2.8–3.7 points.

## What I built

1. **A diarization-only training target** ([`scripts/link_fold_training.py`](scripts/link_fold_training.py)
   `--target speech`): with transcripts, most target tokens are language-specific words, so the loss is mostly about
   recognition. The `[Speech]` target keeps speakers and times and drops the words.
2. **LoRA fine-tuning** of the Qwen2 backbone (attention + MLP, rank 16, α 32) with the acoustic and semantic
   tokenizers frozen; 1 epoch, 391 updates, effective batch 16 calls, 2× L40S, bf16. Audio resampled 8 → 24 kHz.
   [`scripts/train_lora.py`](scripts/train_lora.py) patches VibeVoice's own LoRA script at a pinned commit (sdpa
   attention, a memory-lean loss so 10-minute calls fit on a 48 GB GPU, multi-GPU);
   [`scripts/prepare_babel_training.py`](scripts/prepare_babel_training.py) builds the training examples. The full
   recipe and its deviations from the team protocol are recorded per run in [`runs/`](runs).
3. **Robust decoding** ([`scripts/run_vibevoice_babel.py`](scripts/run_vibevoice_babel.py)): greedy first; when the
   model falls into a repetition loop, cut back to the last complete segment and resume with sampling (T 0.3–0.9, top-p 0.9, up to 8 attempts).
4. **Output → RTTM conversion** ([`scripts/vibevoice_to_rttm.py`](scripts/vibevoice_to_rttm.py)). VibeVoice has no
   VAD; speech vs silence must be read from the text. The rule ([`docs/SEGMENTATION_RULE.md`](docs/SEGMENTATION_RULE.md))
   matches how the reference RTTMs were built, assigns speaker-less `[Speech]` segments to the nearest speaker, and
   runs a tag census so an unknown tag is never dropped silently.
5. **Recovery of truncated output** ([`scripts/vibevoice_collect_json.py`](scripts/vibevoice_collect_json.py)): parses
   broken JSON object by object (115–205 of 1,583 outputs per run needed it) and maps Bengali `OP1`/`BP` ids.
6. **Reporting** ([`scripts/vibevoice_report.py`](scripts/vibevoice_report.py)): per-language and pooled DER split into
   miss / false alarm / confusion.

The converter and collector use the Python standard library only:

```bash
python scripts/vibevoice_to_rttm.py selftest
python scripts/vibevoice_to_rttm.py census  --in-dir <json dir>
python scripts/vibevoice_to_rttm.py convert --in-dir <json dir> --out-dir <rttm dir> --census tags.tsv
```

## Reproduce

Environment → data preparation → train fold k → inference → `vibevoice_collect_json.py` →
`vibevoice_to_rttm.py convert` → team scorer → `vibevoice_report.py`. The commands are in
[`docs/REPRODUCE.md`](docs/REPRODUCE.md); it needs Babel and the team's capstone repository.

```bash
sbatch slurm/prepare_data.sbatch
sbatch --export=ALL,FOLD=1 slurm/train_fold.sbatch
sbatch --export=ALL,FOLD=1 slurm/inference.sbatch
```

These are cleaned-up versions of the cluster scripts behind the runs; the cleaned-up versions have not been re-run
end to end on a GPU.

## Not included

IARPA Babel is licensed through the LDC, so this repository holds no audio, transcripts, predictions or model
weights. The experiment protocol, language groups and DER scorer belong to the team's capstone repository; the
report script expects that layout (`CAPSTONE_ROOT`).

## Acknowledgements

Capstone team and advisors of NYU Center for Data Science, Project Ranunculus.
[VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR) by Microsoft; its
[code](https://github.com/microsoft/VibeVoice) is MIT licensed and is used as a dependency, not copied. The
segment-keeping rule in `prepare_babel_training.py` comes from the course's reference builder.
