"""Collect VibeVoice-ASR raw outputs into the converter's input layout.

For every recording on the frozen dev list, find the model's raw generated text (<audio_id>.raw.txt, written by
run_vibevoice_babel.py) and write <out-dir>/<corpus>/<recording_id>.json holding the raw segments exactly as the
model wrote them ({"Start", "End", "Speaker", "Content"}). The recording id is the REFERENCE id, so Bengali audio
BABEL_OP1_103_* is written as BABEL_BP_103_*. Raw text that is not valid JSON (loops cut off by the length cap) is
recovered object by object, as in the decoding pipeline. Standard library only.

    python scripts/vibevoice_collect_json.py --recordings results/reference/dev_recordings.tsv \
        --raw-root <dir searched recursively for *.raw.txt> [--raw-root ...] --out-dir <dir>
Later --raw-root entries win when the same recording appears twice (e.g. a loop-recovery rerun over a first pass).
"""
import argparse
import csv
import json
import re
from pathlib import Path

OBJ = re.compile(r'\{[^{}]*\}')


def canon(recording_id):
    """'BABEL_OP1_103_00000_20000101_000000' -> '103_00000_20000101_000000' (drops the release prefix)."""
    return '_'.join(recording_id.split('_')[2:])


def parse_raw(text):
    start = text.find('[')
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += text[i] == '['
            depth -= text[i] == ']'
            if depth == 0:
                try:
                    data = json.loads(text[start:i + 1])
                    if isinstance(data, list):
                        return data, 'full'
                except json.JSONDecodeError:
                    pass
                break
    segs = []
    for m in OBJ.finditer(text):
        try:
            segs.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    return segs, 'salvaged' if segs else 'none'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--recordings', required=True)
    p.add_argument('--raw-root', action='append', required=True)
    p.add_argument('--out-dir', required=True)
    a = p.parse_args()

    raw = {}
    for root in a.raw_root:
        for f in Path(root).rglob('*.raw.txt'):
            raw[canon(f.name[:-len('.raw.txt')])] = f
    status = {'full': 0, 'salvaged': 0, 'none': 0, 'missing': 0}
    with open(a.recordings, newline='') as fh:
        rows = list(csv.DictReader(fh, delimiter='\t'))
    for row in rows:
        src = raw.get(canon(row['recording_id']))
        if src is None:
            status['missing'] += 1
            print(f'MISSING {row["corpus"]}/{row["recording_id"]}')
            continue
        segs, how = parse_raw(src.read_text(errors='ignore'))
        segs = [s for s in segs if isinstance(s, dict) and 'Start' in s and 'End' in s]
        status[how] += 1
        out = Path(a.out_dir) / row['corpus'] / f'{row["recording_id"]}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(segs, ensure_ascii=False))
    print(json.dumps({'recordings': len(rows), **status}))


if __name__ == '__main__':
    main()
