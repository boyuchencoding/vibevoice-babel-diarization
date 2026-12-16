#!/usr/bin/env python
"""
Build VibeVoice-ASR fine-tuning data from Babel: one merged audio file + one JSON label per call.

Segments follow the rules of the course's reference builder (make_babel_merged_rttm.py), so training labels and
reference RTTMs have the same timing: a segment is the span between two consecutive [timestamp] lines of one
channel, and it is kept if text is left after sanitize_text(), which is taken from that script.

Audio: inLine + outLine summed at 8 kHz (scaled down only if the sum would clip), saved as 16-bit FLAC. The
VibeVoice loader resamples it to 24 kHz. (Inference resamples each channel first and then sums.)
Speakers are numbered 0/1 by order of first speech.

    python scripts/prepare_babel_training.py \
        --babel-root $DATA_ROOT/babel --corpus IARPA_BABEL_BP_107 --out-dir $OUT_ROOT/data/full/IARPA_BABEL_BP_107
Output: <out-dir>/train/<record_id>.{flac,json}. Babel is licensed: never commit or share this output.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from run_vibevoice_babel import find_audio_pairs, load_channel  # noqa: E402

SR = 8000
STAMP = re.compile(r"\[(.+?)\]")


def sanitize_text(raw):
    """From make_babel_merged_rttm.py: decides whether a line counts as speech."""
    text = re.sub(r"<[^>]+>", " ", raw.strip())
    text = re.sub(r"\(\s*\)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_content(raw):
    """Text for VibeVoice's Content field: tags and unintelligible markers removed."""
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"\(\(\s*\)\)", " ", text)         # (( )) = unintelligible, nothing to transcribe
    text = text.replace("((", "").replace("))", "")  # ((word)) = uncertain word -> keep word
    return " ".join(text.split())


def segments_with_text(path):
    """[(start, end, text)] with the reference builder's timing."""
    blocks = []  # [timestamp, [lines that follow it]]
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        stamp = STAMP.fullmatch(line)
        if stamp:
            blocks.append((float(stamp.group(1)), []))
        elif line and blocks:
            blocks[-1][1].append(line)
    return [(start, end, clean_content(" ".join(lines)))
            for (start, lines), (end, _) in zip(blocks, blocks[1:])
            if end > start and any(sanitize_text(x) for x in lines)]


def merged_8k(paths):
    import torchaudio.functional as AF
    chans = []
    for p in paths:
        w, sr = load_channel(p)
        chans.append(np.asarray(AF.resample(w, sr, SR) if sr != SR else w, dtype=np.float32))
    n = min(map(len, chans))
    x = chans[0][:n] + chans[1][:n]
    peak = float(np.abs(x).max()) if n else 0.0
    return x * (0.99 / peak) if peak > 0.99 else x


def main():
    ap = argparse.ArgumentParser(description="Build VibeVoice-ASR training data for one Babel corpus.")
    ap.add_argument("--babel-root", type=Path, required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split", default="training")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    cdir = args.babel_root / args.corpus
    base = cdir / "conversational" / args.split
    # native script; romanized only where a corpus has nothing else
    tdir = next(d for d in (base / "transcription", base / "transcript_roman") if d.exists())
    texts = {p.name: p for p in tdir.rglob("*.txt")}
    out = args.out_dir / "train"
    out.mkdir(parents=True, exist_ok=True)

    calls = seconds = n_segs = 0
    for rid, *audio_paths in find_audio_pairs(cdir, args.split):
        tx = [texts.get(f"{rid}_{chan}.txt") for chan in ("inLine", "outLine")]
        if None in tx:
            continue
        audio = merged_8k(audio_paths)
        dur = len(audio) / SR
        segs = sorted(((s, e, t, c) for c in (0, 1) for s, e, t in segments_with_text(tx[c]) if s < dur),
                      key=lambda x: x[:2])
        if not segs:
            continue
        first = segs[0][3]
        label = {"audio_duration": round(dur, 3), "audio_path": f"{rid}.flac",
                 "segments": [{"speaker": int(c != first), "text": t, "start": round(s, 2),
                               "end": round(min(e, dur), 2)} for s, e, t, c in segs]}
        sf.write(out / f"{rid}.flac", audio, SR, subtype="PCM_16", format="FLAC")
        (out / f"{rid}.json").write_text(json.dumps(label, ensure_ascii=False, indent=1))
        calls, seconds, n_segs = calls + 1, seconds + dur, n_segs + len(segs)
    print(f"{args.corpus}/{args.split} ({tdir.name}): {calls} calls, {seconds / 3600:.1f} h audio, {n_segs} segments")


if __name__ == "__main__":
    main()
