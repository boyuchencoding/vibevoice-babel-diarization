# VibeVoice-ASR: from transcript segments to diarization RTTM

Implementation: `scripts/vibevoice_to_rttm.py` (standard library only).

VibeVoice has no VAD. It writes `{"Start","End","Speaker","Content"}` lines; speech vs silence has to be read from
`Content`. The reference side drops segments that hold no word (`make_babel_merged_rttm.py`), so the hypothesis side
uses the matching rule.

## Rule

| Segment content | Decision |
|---|---|
| contains at least one word after removing `[...]` tags (any script) | speech |
| tags only, any of `[Speech]`, `[Unintelligible Speech]` | speech |
| tags only, all of `[Silence]` `[Noise]` `[Music]` `[Human Sounds]` `[Environmental Sounds]` `[Laughter]` `[Cough]` | silence |
| tag in neither list, or empty content | silence, and listed in the tag census |

- Silence is dropped even if the line carries a speaker.
- Speech without a speaker (typically `[Speech]`) takes the speaker of the nearest attributed speech segment in time
  (ties: the earlier one); `unk` if the recording has none.
- A tag does not make a segment silence when words are present (`well [Laughter] yes` is speech, whole segment).
- Overlap is not touched: two lines with overlapping times stay two speakers.

The rule was first used on the cluster as the "corrected conversion" (it lowered the original model's DER by 2.8-3.7
points against a converter that dropped every speaker-less line). This file makes it explicit and reviewable.

## Known limits (to measure, not assume)

- A mixed segment (`well [Laughter] yes`) is labelled speech for its whole length, the same granularity problem as
  Cantonese BP_101 in the reference. Compare false alarm with and without such segments before changing the rule.
- Unknown tags are silence by default. The census shows how many hours that affects.
- VibeVoice may write non-speech tags in the wrong language or loop; this rule does not repair that.

## Procedure

1. Census on the cluster, before trusting the rule:
   `python scripts/vibevoice_to_rttm.py census --in-dir <vv json dir for one language>` over all 25 languages.
   Any row with `tag_class = UNKNOWN` must be classified and added to the sets in the script.
2. Convert: `python scripts/vibevoice_to_rttm.py convert --in-dir <json dir> --out-dir <corpus>/hyp_rttm --census tags.tsv`
   for each corpus, one RTTM per dev recording (file name = recording id; the Bengali OP1/BP naming mismatch must be
   resolved to the reference id first).
3. Register and score with the shared pipeline of the capstone repository: `import_run.py` with `--system vibevoice-asr`,
   then `der_align.py score` at collar 0 and 0.25. The 20-language LoRA run (G2-G5, 100% of training, 1 epoch,
   391 updates) corresponds to Fold 1 (G1 held out); register it as `--condition babel_adapted --fold 1`, and the
   original model as `--condition pretrained`. Record in `run.json`: audio is resampled 8 kHz to 24 kHz per channel
   (not the 16 kHz protocol preprocessing), LoRA rank 16, no validation split, final checkpoint.
4. Report, per language and pooled: DER with miss / false alarm / confusion, and the same numbers on the sub-sets with
   the mixed-tag segments removed, to size the limit above.
