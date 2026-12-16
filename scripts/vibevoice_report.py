"""Per-language and pooled DER (miss / false alarm / confusion) for the VibeVoice runs, from der_align.py output.

    CAPSTONE_ROOT=... python scripts/vibevoice_report.py <run_id> [<run_id> ...]
Pooled numbers sum numerators and denominators over languages before dividing (protocol section 3).
"""
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('CAPSTONE_ROOT', '/path/to/capstone'))
RUNS = sys.argv[1:]
groups = json.loads((ROOT / 'protocol/language_groups.json').read_text())['groups']
group_of = {str(lid): g for g, ids in groups.items() for lid in ids}
names = {}
with open(ROOT / 'results/reference/dev_recordings.tsv', newline='') as fh:
    for r in csv.DictReader(fh, delimiter='\t'):
        names[r['corpus']] = (r['language_id'], r['language'])


def load(run, collar):
    path = ROOT / 'results/runs' / run / 'scoring' / f'collar{collar}_overlap_uem-ref_hyp_extent' / 'languages.tsv'
    with open(path, newline='') as fh:
        return {r['corpus']: r for r in csv.DictReader(fh, delimiter='\t')}


def pct(rows):
    total = sum(int(r['total_us']) for r in rows) or 1
    miss, fa, conf = (sum(int(r[k]) for r in rows) for k in ('miss_us', 'fa_us', 'conf_us'))
    return [100 * (miss + fa + conf) / total, 100 * miss / total, 100 * fa / total, 100 * conf / total]


def cell(v):
    return ' / '.join(f'{x:.1f}' for x in v)


for collar in ('0.00', '0.25'):
    data = {run: load(run, collar) for run in RUNS}
    corpora = sorted(data[RUNS[0]], key=lambda c: (group_of.get(names[c][0], '?'), names[c][0]))
    print(f'\n### Collar {collar} (total width), DER / miss / false alarm / confusion, % of reference speech\n')
    print('| Language | Group | ' + ' | '.join(RUNS) + ' |')
    print('|---|---|' + '---|' * len(RUNS))
    for c in corpora:
        lid, lname = names[c]
        flag = ' (flagged)' if lid == '101' else ''
        print(f'| {lid} {lname}{flag} | {group_of.get(lid, "?")} | ' + ' | '.join(cell(pct([data[r][c]])) for r in RUNS) + ' |')
    pools = {
        'G1 (Fold 1 Unseen)': [c for c in corpora if group_of.get(names[c][0]) == 'G1'],
        'G2-G5 (Fold 1 Seen)': [c for c in corpora if group_of.get(names[c][0]) != 'G1'],
        'G2-G5 without 101 Cantonese': [c for c in corpora if group_of.get(names[c][0]) != 'G1' and names[c][0] != '101'],
        'All 25': corpora,
        'All 25 without 101 Cantonese': [c for c in corpora if names[c][0] != '101'],
    }
    print('\n| Pooled | ' + ' | '.join(RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    for name, cs in pools.items():
        print(f'| {name} ({len(cs)} langs) | ' + ' | '.join(cell(pct([data[r][c] for c in cs])) for r in RUNS) + ' |')
