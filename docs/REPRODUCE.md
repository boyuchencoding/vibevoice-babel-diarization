# Reproduce

Needs IARPA Babel (LDC licence) and the team's capstone repository, which holds the fold
manifests and the scorer. No data, transcripts, RTTMs or
weights are published here.

**1. Environment** (Python 3.12; the runs used 48 GB L40S GPUs)

```bash
git clone https://github.com/microsoft/VibeVoice.git && git -C VibeVoice checkout 1541f59
pip install -r requirements.txt
```

Set the paths in `slurm/common.sh` (or export them) and replace `YOUR_ACCOUNT` in `slurm/*.sbatch`. The jobs run
offline, so download `microsoft/VibeVoice-ASR` (revision `d0c9efdb`) and the `Qwen/Qwen2.5-7B` tokenizer into
`$HF_HOME` first.

**2. Training data** for all 25 languages, then **3. train** fold k and **4. decode** the dev split

```bash
mkdir -p logs
sbatch slurm/prepare_data.sbatch
sbatch --export=ALL,FOLD=1 slurm/train_fold.sbatch
sbatch --export=ALL,FOLD=1 slurm/inference.sbatch     # without FOLD: pretrained model
```

Add `TARGET=speech` to both exports (`--export=ALL,FOLD=1,TARGET=speech`) for the `[Speech]` target. Outputs are named
`text_fold1` or `speech_fold1`; everything else is the same.

**5. Raw text to RTTM** (rule: `docs/SEGMENTATION_RULE.md`)

```bash
python scripts/vibevoice_collect_json.py --recordings $CAPSTONE_ROOT/results/reference/dev_recordings.tsv \
    --raw-root $OUT_ROOT/raw/text_fold1 --out-dir $OUT_ROOT/json/text_fold1
for d in $OUT_ROOT/json/text_fold1/*/; do c=$(basename $d)
  python scripts/vibevoice_to_rttm.py convert --in-dir $d --out-dir $OUT_ROOT/rttm/text_fold1/$c; done
```

**6. Score and report.** Register the RTTMs and score them with the team's `import_run.py` and `der_align.py`
(see that repository), then:

```bash
CAPSTONE_ROOT=/path/to/capstone python scripts/vibevoice_report.py <run_id> [<run_id> ...]
```

## Notes on the recorded runs

- `runs/*.json` covers the pretrained model and the text target. The `[Speech]` runs used the same recipe (same folds,
  391 updates, seed 0, same decoding); only the segment text in the labels differs.
- The files here are cleaned-up versions of the scripts that produced the runs: cluster paths became variables and
  the per-fold job files became one job with `FOLD`.
- Training audio is summed at 8 kHz and then resampled to 24 kHz by the VibeVoice loader. At inference each channel is
  resampled to 24 kHz first and then summed. The `preprocessing` field in `runs/*.json` describes inference.
- Fold 1 was trained for one epoch, which is 391 updates (6,243 calls, 16 per update). Folds 2-5 were fixed to the same
  391 updates. `configs/lora.json` sets both, so one config covers all folds.
- The trainer seed is 0. The `seed: 42` in `runs/*.json` is the protocol's label, not the trainer seed.
- Sampling after a repetition loop is not seeded, so recovered calls can differ slightly between runs.
