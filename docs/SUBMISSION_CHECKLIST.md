# Submission checklist

Deadline: 2026-07-13 10:00 IST / 2026-07-13 00:30 EDT. Target a two-hour safety
buffer. Saving a draft is not submission.

## Human eligibility and rules

- [x] Participant confirmed student eligibility on 2026-07-12.
- [ ] Team size is 1–4 and no prohibited cross-team sharing occurred.
- [ ] All submitted project artifacts were created inside the official build window.
- [ ] Only one final entry is selected.
- [ ] MIT licensing and third-party model/package licenses are reviewed.
- [ ] No private or identifying shop/customer data is published.

## Real execution gate

- [x] Notebook uses `google/gemma-3/transformers/gemma-3-4b-it/1` on CPU with
      `torch_dtype="auto"`.
- [x] Notebook runs offline on Kaggle CPU from top to bottom (v5, two selected
      synthetic cases, 1,481.381713 seconds).
- [x] Actual model inference—not mock, fixture replay, or proprietary API—drives
      semantic compilation and action-card rendering.
- [x] Completed kernel URL/version recorded.
- [x] Downloaded output includes model, runtime, prompt/schema, fixture, source,
      output, and report hashes.
- [x] Aggregate 2/2 pipeline passes and 58/66 selected checks reconcile with
      per-case results (29/33 for HS-001 and 29/33 for HS-003).
- [x] Failed-check names, v4 failure, and post-hoc replay boundary remain visible.
- [x] README, writeup, model card, and demo script use only receipt-supported
      claims.
- [x] Local 4B evidence remains labeled local and separate from Kaggle v5.

## Code and notebook

- [x] Public repository is non-empty and accessible while logged out:
  `https://github.com/Amarel-Taylor-Scott/hisabsaathi-gemma-bharat`.
- [x] MIT `LICENSE` present.
- [x] Setup and reproduction commands tested from a clean environment.
- [ ] Public Kaggle notebook is attached in Project Files; public visibility is
  already verified, while v6 is a no-code-change publication rerun.
- [x] Notebook renders outputs and identifies the exact model source.
- [ ] No tokens, cookies, environment dumps, customer data, or machine-local paths.
- [x] Tests and evaluation fixtures are included.

## Writeup

- [ ] Title and subtitle entered.
- [ ] Track selected: Build With Gemma.
- [ ] Focus area stated: Productivity and Daily Life.
- [x] Draft body is at most 1,500 words.
- [x] Problem, approach, architecture, Gemma role, results, limitations, and next
      steps are present.
- [x] All 4B result statements use receipt-supported measurements and truthful
      failure language.
- [ ] Public notebook, repository/project, and video URLs attached.

## Media

- [x] Final cover asset exists and was created during the build window.
- [ ] Final cover attached to the Kaggle Media Gallery.
- [ ] At least two legible real-demo screenshots included.
- [x] Receipt-bound video is 139.04 seconds, below the three-minute limit.
- [ ] Video is public or unlisted on YouTube, not private.
- [x] Generated video includes the downloaded Kaggle notebook HTML screenshot
      and receipt-bound v5 results rather than unsupported mock output.
- [ ] Audio, cursor size, text size, and pacing checked on a phone-sized player.

## Final publication

- [x] Public live-demo project link requires no login or paywall:
  `https://amarel-taylor-scott.github.io/hisabsaathi-gemma-bharat/`.
- [x] Kaggle notebook public visibility verified by anonymous HTTP and ordinary
  public kernel search.
- [x] Public v6 rerun completed and its downloaded outputs replicated v5's 2/2
  pipeline passes and 58/66 selected checks with no nonvolatile JSON differences.
- [ ] YouTube playback verified.
- [ ] Kaggle Writeup **Submit** button pressed.
- [ ] Final selected entry confirmed.
- [ ] Writeup, notebook, repository, and video opened logged out/incognito.
- [ ] Submission timestamp captured before the cutoff.
