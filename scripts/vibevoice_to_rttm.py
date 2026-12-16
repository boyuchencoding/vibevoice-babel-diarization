"""Convert VibeVoice-ASR output (JSON segments) to RTTM with one fixed speech/silence rule.

VibeVoice writes a transcript as {"Start": s, "End": s, "Speaker": n, "Content": "..."}. Content is words,
bracketed non-speech labels such as [Silence], or a mix. The rule (protocol/VIBEVOICE_SEGMENTATION.md):

  1. Remove bracketed tags from Content. If a word is left, the segment is speech.
  2. Otherwise the segment holds tags only. It is speech if any tag is in SPEECH_TAGS, silence if all are in
     SILENCE_TAGS. A tag in neither set is treated as silence and listed in the census (never dropped quietly).
  3. A speech segment with no Speaker is given the speaker of the nearest attributed speech segment in time
     (ties: the earlier one); with no attributed segment at all, the label "unk".
  4. A silence segment is dropped even when it carries a speaker.

Input: one JSON file per recording, <in-dir>/<recording_id>.json, a list of segments or {"segments": [...]}.
Standard library only.

    python scripts/vibevoice_to_rttm.py convert --in-dir <json dir> --out-dir <rttm dir> [--census tags.tsv]
    python scripts/vibevoice_to_rttm.py census  --in-dir <json dir>
    python scripts/vibevoice_to_rttm.py selftest
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

SILENCE_TAGS = {'silence', 'noise', 'music', 'human sounds', 'environmental sounds', 'laughter', 'cough'}
SPEECH_TAGS = {'speech', 'unintelligible speech'}
TAG = re.compile(r'\[([^\[\]]*)\]')
UNATTRIBUTED = (None, '', -1, '-1', 'null', 'none')


def segments_of(path):
    data = json.loads(Path(path).read_text())
    data = data['segments'] if isinstance(data, dict) else data
    return [{'start': float(s['Start']), 'end': float(s['End']), 'speaker': s.get('Speaker'),
             'content': s.get('Content') or ''} for s in data]


def classify(content):
    """Return (kind, tags): kind is 'speech' or 'silence'; tags are the lower-cased bracketed labels."""
    tags = [t.strip().lower() for t in TAG.findall(content)]
    if re.search(r'\w', TAG.sub(' ', content)):
        return 'speech', tags
    if any(t in SPEECH_TAGS for t in tags):
        return 'speech', tags
    return 'silence', tags  # all tags silence, unknown tags, or empty content


def to_speech(segments):
    """Apply the rule; return [(start, end, speaker)] for speech segments."""
    kept = [(s, classify(s['content'])[0] == 'speech') for s in segments if s['end'] > s['start']]
    kept = [s for s, is_speech in kept if is_speech]
    named = [s for s in kept if s['speaker'] not in UNATTRIBUTED]
    out = []
    for s in kept:
        speaker = s['speaker']
        if speaker in UNATTRIBUTED:
            def gap(o):
                return max(o['start'] - s['end'], s['start'] - o['end'], 0.0)
            near = min(named, key=lambda o: (gap(o), o['start']), default=None)
            speaker = near['speaker'] if near else 'unk'
        out.append((s['start'], s['end'], f'spk{speaker}' if str(speaker).lstrip('-').isdigit() else str(speaker)))
    return sorted(out)


def write_rttm(path, recording_id, speech):
    lines = [f'SPEAKER {recording_id} 1 {a:.3f} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>'
             for a, b, spk in speech if round(b - a, 3) > 0]
    Path(path).write_text('\n'.join(lines) + ('\n' if lines else ''))


def census(paths):
    counts = Counter()
    for path in paths:
        for s in segments_of(path):
            kind, tags = classify(s['content'])
            attributed = 'spk' if s['speaker'] not in UNATTRIBUTED else 'nospk'
            for tag in tags or ['<none>']:
                known = 'speech' if tag in SPEECH_TAGS else 'silence' if tag in SILENCE_TAGS else 'UNKNOWN'
                counts[(tag, known, attributed, kind)] += s['end'] - s['start']
    return counts


def print_census(counts, out=None):
    rows = ['tag\ttag_class\tspeaker\tsegment_kind\thours']
    rows += [f'{t}\t{k}\t{a}\t{kind}\t{sec / 3600:.3f}' for (t, k, a, kind), sec in sorted(counts.items())]
    text = '\n'.join(rows) + '\n'
    Path(out).write_text(text) if out else sys.stdout.write(text)


def selftest():
    cases = [('hello there', 'speech'), ('[Silence]', 'silence'), ('[Cough]', 'silence'), ('[Laughter][Cough]', 'silence'),
             ('[Speech]', 'speech'), ('[Unintelligible Speech]', 'speech'), ('well [Laughter] yes', 'speech'),
             ('[Music] [Speech]', 'speech'), ('[Weird Tag]', 'silence'), ('', 'silence'), ('[Noise]  ', 'silence'),
             ('[Human Sounds]', 'silence'), ('xin chào', 'speech'), ('你好', 'speech')]
    for text, expected in cases:
        assert classify(text)[0] == expected, (text, expected)
    segs = [{'start': 0, 'end': 2, 'speaker': 0, 'content': 'hi'}, {'start': 2, 'end': 3, 'speaker': 1, 'content': '[Silence]'},
            {'start': 3, 'end': 4, 'speaker': None, 'content': '[Speech]'}, {'start': 5, 'end': 7, 'speaker': 1, 'content': 'ok'},
            {'start': 6, 'end': 6, 'speaker': 1, 'content': 'zero length'}]
    assert to_speech(segs) == [(0, 2, 'spk0'), (3, 4, 'spk0'), (5, 7, 'spk1')], to_speech(segs)
    assert to_speech([{'start': 0, 'end': 1, 'speaker': None, 'content': '[Speech]'}]) == [(0, 1, 'unk')]
    print('selftest ok')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=['convert', 'census', 'selftest'])
    p.add_argument('--in-dir')
    p.add_argument('--out-dir')
    p.add_argument('--census', help='convert: also write the tag census here')
    a = p.parse_args()
    if a.mode == 'selftest':
        return selftest()
    paths = sorted(Path(a.in_dir).glob('*.json'))
    assert paths, f'no *.json in {a.in_dir}'
    if a.mode == 'census':
        return print_census(census(paths))
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        write_rttm(out_dir / f'{path.stem}.rttm', path.stem, to_speech(segments_of(path)))
    if a.census:
        print_census(census(paths), a.census)
    print(f'{len(paths)} recordings -> {out_dir}')


if __name__ == '__main__':
    main()
