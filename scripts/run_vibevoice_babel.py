#!/usr/bin/env python
"""
Run VibeVoice-ASR on merged Babel channel pairs and save the raw model output.

- inLine and outLine are resampled to 24 kHz and summed (the processor does not resample arrays)
- decoding is greedy first; on a repetition loop the output is cut back to the last complete segment
  and continued with light sampling (see generate_with_recovery)
- the generated text is saved as <out-dir>/<corpus>/<audio_id>.raw.txt, the input of
  vibevoice_collect_json.py; --resume reuses it
- a quick DER (pyannote.metrics, collar 0.0 and 0.25, overlap included) is printed per file. It is a
  sanity check only: it does not apply docs/SEGMENTATION_RULE.md and is not the source of the
  reported numbers, which come from vibevoice_to_rttm.py + the team scorer

Reference RTTMs are read from <rttm-root>/<corpus>/<split>/rttm/<record_id>.rttm.
"""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

TARGET_SR = 24000


# ---------------------------------------------------------------- data


def find_audio_pairs(corpus_dir: Path, split: str):
    """[(record_id, in_path, out_path)] for every call that has both channels."""
    pairs = []
    for branch in ("conversational", "scripted"):
        calls = defaultdict(dict)
        for p in sorted((corpus_dir / branch / split / "audio").rglob("*")):
            rid, sep, chan = p.stem.rpartition("_")
            if sep and chan.lower() in ("inline", "outline") and p.suffix.lower() in (".sph", ".wav") and p.is_file():
                calls[rid].setdefault(chan.lower(), p)
        pairs += [(rid, c["inline"], c["outline"]) for rid, c in sorted(calls.items()) if len(c) == 2]
    return pairs


def load_channel(path: Path):
    """Load one channel as mono float32 at its native rate."""
    try:
        import soundfile as sf

        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(wav.mean(axis=1)), sr
    except Exception:
        import torchaudio  # fallback for files soundfile cannot read

        wav, sr = torchaudio.load(str(path))
        return wav.mean(dim=0), sr


def load_merged_24k(in_path: Path, out_path: Path):
    import torchaudio.functional as AF

    chans = []
    for p in (in_path, out_path):
        w, sr = load_channel(p)
        if sr != TARGET_SR:
            w = AF.resample(w, sr, TARGET_SR)
        chans.append(w)
    n = min(c.shape[0] for c in chans)
    merged = chans[0][:n] + chans[1][:n]
    return merged.numpy().astype(np.float32)


def find_ref(rttm_dir: Path, rid: str):
    """Reference RTTM for a record. Some corpora name the same call differently in audio and
    reference (OP1_103 audio vs BP_103 RTTM), so fall back to matching the part after the prefix."""
    p = rttm_dir / f"{rid}.rttm"
    if p.exists():
        return p
    hits = sorted(rttm_dir.glob(f"BABEL_*_{canon(rid)}.rttm"))
    return hits[0] if len(hits) == 1 else None


def canon(rid: str) -> str:
    """'BABEL_OP1_103_00000_20000101_000000' -> '103_00000_20000101_000000'"""
    return "_".join(rid.split("_")[2:])


# ---------------------------------------------------------------- RTTM


def parse_rttm(path: Path):
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=path.stem)
    for i, line in enumerate(path.read_text(errors="ignore").splitlines()):
        parts = line.split()
        if len(parts) >= 8 and parts[0] == "SPEAKER":
            start, dur = float(parts[3]), float(parts[4])
            ann[Segment(start, start + dur), i] = parts[7]
    return ann


def to_seconds(x):
    """VibeVoice timestamps are usually floats; accept 'hh:mm:ss.xx' too."""
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().rstrip("s")
    if ":" in s:
        total = 0.0
        for part in s.split(":"):
            total = total * 60 + float(part)
        return total
    return float(s)


def segments_to_annotation(segments, uri):
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=uri)
    bad = 0
    for i, seg in enumerate(segments):
        # Non-speech events like {"Content": "[Silence]"} come without a Speaker; they are not speech.
        if seg.get("speaker_id") is None:
            continue
        try:
            start = to_seconds(seg["start_time"])
            end = to_seconds(seg["end_time"])
            spk = f"spk{seg['speaker_id']}"
        except (KeyError, ValueError, TypeError):
            bad += 1
            continue
        if end > start:
            ann[Segment(start, end), i] = spk
        else:
            bad += 1
    return ann, bad


KEY_MAP = {"Start time": "start_time", "Start": "start_time", "End time": "end_time", "End": "end_time",
           "Speaker ID": "speaker_id", "Speaker": "speaker_id", "Content": "text"}


def salvage_segments(raw: str):
    """Fallback when the full JSON does not parse (e.g. output cut off by max_new_tokens):
    recover every complete {...} object individually."""
    segs = []
    for m in re.finditer(r"\{[^{}]*\}", raw):
        try:
            item = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        seg = {KEY_MAP[k]: v for k, v in item.items() if k in KEY_MAP}
        if "start_time" in seg and "end_time" in seg:
            segs.append(seg)
    return segs


def write_rttm(ann, path: Path):
    with path.open("w") as f:
        for seg, _, spk in ann.itertracks(yield_label=True):
            f.write(
                f"SPEAKER {ann.uri} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {spk} <NA> <NA>\n"
            )


# ---------------------------------------------------------------- loop-aware generation


class RepetitionStop:
    """StoppingCriteria: stop when the last `window` generated tokens are periodic with a
    short period (e.g. 'ừ, ừ, ừ, ...' has period 2). Real speech never repeats one short
    token pattern for hundreds of tokens, so this only fires on degenerate loops."""

    def __init__(self, prompt_len, window=240, max_period=64, check_every=16):
        self.prompt_len, self.window, self.max_period, self.check_every = prompt_len, window, max_period, check_every
        self.fired = False

    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[0, self.prompt_len:]
        n = gen.shape[0]
        if n < self.window + self.max_period or n % self.check_every:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        tail = gen[-(self.window + self.max_period):]
        last = tail[-self.window:]
        for p in range(1, self.max_period + 1):
            if torch.equal(last, tail[-self.window - p:-p]):
                self.fired = True
                return torch.ones(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def last_complete_segment_cut(processor, ids):
    """Return k such that ids[:k] ends right after the last complete JSON segment ('},')."""
    text = processor.decode(ids, skip_special_tokens=False)
    pos = text.rfind("},")
    if pos == -1:
        return 0
    target = pos + 2
    lo, hi = 0, len(ids)  # smallest k with len(decode(ids[:k])) >= target
    while lo < hi:
        mid = (lo + hi) // 2
        if len(processor.decode(ids[:mid], skip_special_tokens=False)) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def generate_with_recovery(model, processor, inputs, base_cfg, total_budget, max_attempts):
    """Greedy first. If a repetition loop (or the token cap) stops generation, cut back to the
    last complete segment and continue from there with light sampling. Returns (ids, info)."""
    from transformers import StoppingCriteriaList

    prompt_ids = inputs["input_ids"]
    prefix = torch.empty(0, dtype=prompt_ids.dtype, device=prompt_ids.device)
    info = {"attempts": 0, "loops": 0, "capped": 0}
    temps = [None, 0.3, 0.5, 0.7, 0.9]
    eos = processor.tokenizer.eos_token_id

    for attempt in range(max_attempts):
        info["attempts"] = attempt + 1
        ids_in = torch.cat([prompt_ids, prefix.unsqueeze(0)], dim=1)
        extra = prefix.shape[0]
        step_inputs = dict(inputs)
        step_inputs["input_ids"] = ids_in
        step_inputs["attention_mask"] = torch.cat(
            [inputs["attention_mask"], torch.ones((1, extra), dtype=inputs["attention_mask"].dtype, device=ids_in.device)], dim=1)
        step_inputs["acoustic_input_mask"] = torch.cat(
            [inputs["acoustic_input_mask"], torch.zeros((1, extra), dtype=torch.bool, device=ids_in.device)], dim=1)

        stopper = RepetitionStop(prompt_len=ids_in.shape[1])
        cfg = dict(base_cfg, max_new_tokens=max(256, total_budget - extra),
                   stopping_criteria=StoppingCriteriaList([stopper]))
        t = temps[min(attempt, len(temps) - 1)]
        if t is None:
            cfg["do_sample"] = False
        else:
            cfg.update(do_sample=True, temperature=t, top_p=0.9)

        with torch.no_grad():
            out = model.generate(**step_inputs, **cfg)
        new = out[0, ids_in.shape[1]:]
        gen = torch.cat([prefix, new])

        finished = new.numel() > 0 and int(new[-1]) == eos and not stopper.fired
        if finished:
            return gen, info
        if stopper.fired:
            info["loops"] += 1
        else:
            info["capped"] += 1
        if gen.shape[0] >= total_budget:
            break  # budget exhausted
        k = last_complete_segment_cut(processor, gen)
        # if we could not advance past the previous prefix, still keep it and resample from there
        prefix = gen[:max(k, prefix.shape[0])] if k > 0 else prefix
    return gen, info


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--babel-root", type=Path, required=True)
    ap.add_argument("--rttm-root", type=Path, required=True)
    ap.add_argument("--corpora", required=True, help="comma-separated, e.g. IARPA_BABEL_BP_107")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--max-files", type=int, default=0, help="cap per corpus (0 = no cap)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="microsoft/VibeVoice-ASR")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    # A clean 10-min call needs ~6-7k tokens. The budget is shared across recovery attempts.
    ap.add_argument("--max-new-tokens", type=int, default=20000)
    ap.add_argument("--max-attempts", type=int, default=8,
                    help="1 = plain greedy; >1 = loop detection + continue-from-last-segment")
    ap.add_argument("--keys-file", type=Path, default=None, help="only run these record ids (one per line)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="reuse saved <record>.raw.txt instead of regenerating")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--lora-path", type=Path, default=None, help="fine-tuned LoRA adapter dir (merged at load)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    from pyannote.metrics.diarization import DiarizationErrorRate
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[init] device={device} gpu={torch.cuda.get_device_name(0) if device == 'cuda' else '-'}", flush=True)

    t0 = time.perf_counter()
    processor = VibeVoiceASRProcessor.from_pretrained(args.model, language_model_pretrained_name=args.tokenizer)
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation=args.attn, trust_remote_code=True
    ).to(device).eval()
    if args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.lora_path)).merge_and_unload().eval()
        print(f"[init] merged LoRA adapter from {args.lora_path}", flush=True)
    print(f"[init] model loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    gen_cfg = dict(
        max_new_tokens=args.max_new_tokens,
        pad_token_id=processor.pad_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        do_sample=False,  # greedy, deterministic
    )

    rng = random.Random(args.seed)
    rows = []
    totals = defaultdict(lambda: {c: DiarizationErrorRate(collar=c) for c in (0.0, 0.25)})

    for corpus in [c.strip() for c in args.corpora.split(",") if c.strip()]:
        items = []
        for rid, ip, op in find_audio_pairs(args.babel_root / corpus, args.split):
            ref = find_ref(args.rttm_root / corpus / args.split / "rttm", rid)
            if ref is not None:
                items.append((rid, ip, op, ref))
        if args.nshards > 1:  # split one language across several GPUs
            items = [it for i, it in enumerate(items) if i % args.nshards == args.shard]
        if args.keys_file is not None:
            wanted = set(args.keys_file.read_text().split())
            items = [it for it in items if it[0] in wanted]
        if args.fraction < 1.0:
            items = rng.sample(items, max(1, round(len(items) * args.fraction)))
        if args.max_files:
            items = items[: args.max_files]
        print(f"\n=== {corpus}: {len(items)} recordings ===", flush=True)

        cdir = args.out_dir / corpus
        cdir.mkdir(parents=True, exist_ok=True)

        for rid, ip, op, ref_path in items:
            try:
                raw_path = cdir / f"{rid}.raw.txt"
                info = {"attempts": 0, "loops": 0, "capped": 0}
                if args.resume and raw_path.exists():
                    raw = raw_path.read_text()
                    dur, gen_s, n_tok, peak_gb = float("nan"), 0.0, -1, 0.0
                else:
                    audio = load_merged_24k(ip, op)
                    dur = len(audio) / TARGET_SR
                    inputs = processor(audio=[audio], return_tensors="pt", padding=True, add_generation_prompt=True)
                    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

                    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
                    t1 = time.perf_counter()
                    if args.max_attempts <= 1:
                        with torch.no_grad():
                            out = model.generate(**inputs, **gen_cfg)
                        gen_ids = out[0, inputs["input_ids"].shape[1]:]
                        info["attempts"] = 1
                    else:
                        gen_ids, info = generate_with_recovery(
                            model, processor, inputs, gen_cfg, args.max_new_tokens, args.max_attempts)
                    gen_s = time.perf_counter() - t1
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0

                    n_tok = int(gen_ids.shape[0])
                    raw = processor.decode(gen_ids, skip_special_tokens=True)
                    raw_path.write_text(raw)

                segments = processor.post_process_transcription(raw)
                parse_ok = "full"
                if not segments:
                    segments = salvage_segments(raw)
                    parse_ok = "salvaged" if segments else "none"

                (cdir / f"{rid}.segments.json").write_text(json.dumps(segments, ensure_ascii=False, indent=1))

                hyp, bad = segments_to_annotation(segments, rid)
                write_rttm(hyp, cdir / f"{rid}.hyp.rttm")
                (cdir / f"{rid}.ref.rttm").write_text(ref_path.read_text())

                ref = parse_rttm(ref_path)
                res = {}
                for c in (0.0, 0.25):
                    comp = totals[corpus][c](ref, hyp, detailed=True)
                    totals["ALL"][c](ref, hyp)
                    tot = comp["total"] or 1.0
                    res[c] = (comp["diarization error rate"], comp["missed detection"] / tot,
                              comp["false alarm"] / tot, comp["confusion"] / tot)

                d0 = res[0.0]
                cover = (hyp.get_timeline().extent().end / dur) if len(hyp) and dur == dur else float("nan")
                print(
                    f"[file] {corpus}/{rid} dur={dur:.0f}s gen={gen_s:.0f}s (RTF {gen_s / dur:.2f}) "
                    f"tok={n_tok} peak={peak_gb:.1f}GB segs={len(segments)} bad={bad} parse_ok={parse_ok} "
                    f"spk={len(hyp.labels())} | c0 DER={d0[0]:.3f} miss={d0[1]:.3f} fa={d0[2]:.3f} conf={d0[3]:.3f} "
                    f"| c025 DER={res[0.25][0]:.3f} | attempts={info['attempts']} loops={info['loops']} "
                    f"capped={info['capped']} coverage={cover:.2f}",
                    flush=True,
                )
                rows.append([corpus, rid, f"{dur:.1f}", f"{gen_s:.1f}", n_tok, f"{peak_gb:.1f}", len(segments),
                             bad, parse_ok, len(hyp.labels())] + [f"{x:.4f}" for x in d0] + [f"{res[0.25][0]:.4f}"]
                            + [info["attempts"], info["loops"], info["capped"], f"{cover:.3f}"])
            except Exception as exc:  # keep going; record the failure
                print(f"[skip] {corpus}/{rid}: {type(exc).__name__}: {exc}", flush=True)
                rows.append([corpus, rid] + ["ERR"] * 18)
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()

    header = ["corpus", "record", "dur_s", "gen_s", "gen_tokens", "peak_gb", "n_segs", "bad_segs",
              "parse_ok", "n_spk", "DER_c0", "miss_c0", "fa_c0", "conf_c0", "DER_c025",
              "attempts", "loops", "capped", "coverage"]
    with (args.out_dir / "per_file.tsv").open("w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")

    print("\n=== SUMMARY (time-weighted; sanity check, not the reported numbers) ===")
    with (args.out_dir / "summary.tsv").open("w") as f:
        f.write("corpus\tDER_c0\tmiss_c0\tfa_c0\tconf_c0\tDER_c025\n")
        for corpus, m in totals.items():
            parts = []
            for c in (0.0, 0.25):
                comp = m[c].accumulated_
                tot = comp["total"] or 1.0
                parts.append((abs(m[c]), comp["missed detection"] / tot, comp["false alarm"] / tot, comp["confusion"] / tot))
            line = f"{corpus}\t{parts[0][0]:.4f}\t{parts[0][1]:.4f}\t{parts[0][2]:.4f}\t{parts[0][3]:.4f}\t{parts[1][0]:.4f}"
            f.write(line + "\n")
            print(line)


if __name__ == "__main__":
    main()
