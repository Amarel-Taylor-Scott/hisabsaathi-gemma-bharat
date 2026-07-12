# HisabSaathi submission handoff

Deadline: 2026-07-13 10:00 IST / 2026-07-13 00:30 EDT. Saving a
Kaggle Writeup draft is not submission.

## Paste-ready entry metadata

**Title:** HisabSaathi: Turn a Kirana Closing Note into Checked Next Steps

**Subtitle:** A small offline Gemma compiler for mixed Bangla, Banglish,
Hinglish, and English sales, UPI, credit, expense, and stock notes.

**Track:** Build With Gemma

**Focus area:** Productivity and Daily Life

**Measured-result sentence:** The downloaded, hash-verified Kaggle v5 run used
`google/gemma-3/transformers/gemma-3-4b-it/1` on offline CPU, completed 2/2
selected synthetic pipelines in 1,481.381713 seconds, and passed 58/66 selected
checks (29/33 for HS-001 and 29/33 for HS-003).

## Exact known URLs

- Competition: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026
- Rules: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/rules
- Kaggle notebook: https://www.kaggle.com/code/taylorsamarel/hisabsaathi-grounded-mixed-language-kirana-ledger
- Public source dataset: https://www.kaggle.com/datasets/taylorsamarel/hisabsaathi-source-build-window
- Public repository: https://github.com/Amarel-Taylor-Scott/hisabsaathi-gemma-bharat
- Public live demo: https://amarel-taylor-scott.github.io/hisabsaathi-gemma-bharat/
- Draft publication PR: https://github.com/Amarel-Taylor-Scott/hisabsaathi-gemma-bharat/pull/1
- Gemma 3 model card: https://ai.google.dev/gemma/docs/core/model_card_3

The public repository was verified without GitHub authentication, and its
remote README hash matched the local submission branch. The YouTube video URL
does not yet exist in the verified handoff state; do not invent it.

The unchanged notebook source was published as Kaggle v6 at 2026-07-12
12:00 EDT. Anonymous HTTP access and ordinary public kernel search both passed.
The public CPU rerun completed in 1,708.110156 seconds and independently
replicated 2/2 pipeline passes and 58/66 selected checks. A normalized comparison
of four JSON outputs found no nonvolatile differences from v5. The demo video
and headline timing remain pinned to their exact v5 evidence packet.

## Submission assets

All paths are relative to the project root unless an absolute path is shown.

- Writeup body: `docs/KAGGLE_WRITEUP_DRAFT.md`
- Cover: `assets/hisabsaathi-cover.png`
- Receipt-bound video: `artifacts/media/hisabsaathi-demo.mp4`
  (139.04 seconds, audio present, SHA-256
  `eb84e3a27a777b34626cdb4d6db13f47ac3dff05271e8e5a191a6cd73b637f39`)
- Notebook screenshot: `artifacts/media/kaggle-notebook-demo.png`
- Additional gallery stills: `artifacts/media/slides/02-real_run.png`,
  `artifacts/media/slides/03-notebook_output.png`,
  `artifacts/media/slides/04-banglish.png`, and
  `artifacts/media/slides/05-ordinary.png`
- Captions: `artifacts/media/captions.srt`
- Paste-ready YouTube metadata: `docs/YOUTUBE_UPLOAD.md`
- Media manifest: `artifacts/media/media_manifest.json`
- Kaggle v5 evidence packet: `artifacts/kaggle/v5/`
- Public Kaggle v6 replication packet: `artifacts/kaggle/v6/`
- Platform receipt: `artifacts/receipts/kaggle_push_v5.json`
- Public replication receipt: `artifacts/receipts/kaggle_push_v6_public.json`
- Public notebook source: `kaggle/hisabsaathi_kaggle.ipynb`

Absolute project root:
`/home/username/new_algo/comps/hisabsaathi-gemma-bharat`

To rebuild receipt-bound media:

```bash
.venv/bin/python -m pip install -e '.[media]'
.venv/bin/python tools/build_demo_media.py \
  --kaggle-output artifacts/kaggle/v5 \
  --out-dir artifacts/media
```

## Claims that may be used

- Exact model: `google/gemma-3/transformers/gemma-3-4b-it/1`, loaded as
  `Gemma3ForConditionalGeneration`, offline Kaggle CPU,
  `torch_dtype="auto"`.
- v5: 2/2 canonical pipeline passes; 58/66 selected checks; 29/33 per case;
  1,481.381713 seconds total wall time.
- HS-001: cash 2,400; UPI 1,650; expenses 300; gross 4,050; operating balance
  3,750 INR; five guarded cards. Failed `language_mode`,
  `transactions_semantic_multiset`, `stock_semantic_multiset`, and
  `ledger.low_stock_items`.
- HS-003: cash 3,100; UPI 2,250; credit 450; gross 5,800; known customer credit
  450 INR; three guarded cards. Failed `transactions_semantic_multiset`,
  `stock_semantic_multiset`, `credit_entries_semantic_multiset`, and
  `ledger.low_stock_items`. One Bengali card mixed Bengali and Devanagari
  characters (`নकद`).

Always pair those claims with the boundary: only two builder-authored synthetic
cases ran. There is no field, robustness, injection-resistance, broad
multilingual-quality, or user-impact result. Pipeline pass includes bounded
deterministic normalization and is not exact semantic agreement.

Preserve the history: v4 recorded HS-001 as a strict-validation failure. The
later post-hoc exact-duplicate-normalizer replay is not a new model/Kaggle run
and does not rewrite v4.

## Remaining human steps

1. Student eligibility was confirmed by the participant on 2026-07-12. Recheck
   that the remaining team/rules declarations are accurate before submission.
2. Use the verified public live-demo URL above in the Kaggle Project Link field;
   keep the public repository URL in the writeup.
3. Attach the now-public, completed Kaggle v6 notebook to the Writeup and verify
   its output and version history while logged out.
4. Upload `artifacts/media/hisabsaathi-demo.mp4` to YouTube as public or
   unlisted—not private—verify playback, and insert the real URL.
5. Attach the cover, video, and at least two legible real-result screenshots to
   the Media Gallery.
6. Paste `docs/KAGGLE_WRITEUP_DRAFT.md`, select the track and focus area, add the
   verified public notebook/repository/video links, and save.
7. Open every public surface logged out/incognito. Confirm no credentials, PII,
   private resources, or inaccessible links are attached.
8. Press the Kaggle Writeup **Submit** button, select the final entry, and save a
   timestamped confirmation before the cutoff.
