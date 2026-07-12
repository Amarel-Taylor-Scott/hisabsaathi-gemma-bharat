# Rules contract

Snapshot time: 2026-07-12 00:30 EDT

Official surfaces:

- Competition: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026
- Overview: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/overview
- Rules: https://www.kaggle.com/competitions/gemma-for-bharat-gd-go-c-jis-university-2026/rules

Submission deadline: 2026-07-13 10:00 IST / 2026-07-13 00:30 EDT.

This build targets:

- Track: Build With Gemma
- Focus area: Productivity and Daily Life
- Required execution target: `google/gemma-3/transformers/gemma-3-4b-it/1`
  on an offline CPU notebook. Live quota inspection at build start showed the
  account's GPU allocation exhausted until 2026-07-18, while CPU remained
  available. A completed three-case Kaggle 1B run produced zero pipeline passes;
  a local 4B HS-001 run completed the canonical pipeline in 59.532 seconds but
  missed an expected reorder fact. The 4B target uses `torch_dtype="auto"`.
  Local evidence must not be presented as a Kaggle 4B result; that requires a
  completed platform receipt.
- Required deliverables: working demo, public code/notebook, Kaggle writeup,
  cover image, public or unlisted YouTube video of at most three minutes, and a
  public project link.
- Writeup limit: 1,500 words.
- Core constraint: Gemma must perform the central semantic inference; a
  proprietary model may not substitute for it.
- Prior-work constraint: substantial project work must not predate the formal
  24-hour build window.
- Publication target: MIT License.

Human gate still requiring confirmation: the participant satisfies the event's
student eligibility requirement.
