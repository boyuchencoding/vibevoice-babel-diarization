#!/usr/bin/env python
"""Collect one fold's training calls in one flat directory (the trainer reads <dir>/*.json).

--target text    links the transcripts as they are
--target speech  writes labels in which every segment's text is "[Speech]"; speakers and times are unchanged, so the
                 model learns who spoke when without learning to transcribe
Audio is always linked, never copied.

The fold manifest (TSV with corpus and recording_id columns) comes from the team's capstone repository. Calls are
matched without the release prefix, because Bengali audio is OP1_103 while its reference is BP_103.

    python scripts/link_fold_training.py --manifest $CAPSTONE_ROOT/protocol/folds/fold1_train.tsv \
        --data-dir $OUT_ROOT/data/full --out-dir $OUT_ROOT/data/fold1
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def canon(rid):
    return "_".join(rid.split("_")[2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True, help="holds <corpus>/train/<record_id>.{json,flac}")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--target", choices=["text", "speech"], default="text")
    a = ap.parse_args()

    index = {(p.parent.parent.name, canon(p.stem)): p.resolve() for p in a.data_dir.glob("*/train/*.json")}
    with a.manifest.open(newline="") as fh:
        want = [(r["corpus"], canon(r["recording_id"])) for r in csv.DictReader(fh, delimiter="\t")]
    missing = [k for k in want if k not in index]
    if missing:
        sys.exit(f"{len(missing)} of {len(want)} manifest calls have no training data, e.g. corpus {missing[0][0]}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for old in a.out_dir.iterdir():
        if old.is_symlink() or old.suffix == ".json":
            old.unlink()
    for key in want:
        label, audio = index[key], index[key].with_suffix(".flac")
        (a.out_dir / audio.name).symlink_to(audio)
        if a.target == "text":
            (a.out_dir / label.name).symlink_to(label)
        else:
            data = json.loads(label.read_text())
            for seg in data["segments"]:
                seg["text"] = "[Speech]"
            (a.out_dir / label.name).write_text(json.dumps(data))
    print(f"{len(want)} calls ({a.target} target) -> {a.out_dir}")


if __name__ == "__main__":
    main()
