# HT, SR and HRR: results on VizWiz and VQAv2

LLaVA-1.5-7B, inference only, 10k-image `mlp3_paper` reconstruction module. HT keeps 144 of 576 visual tokens; SR reweights all 576; HRR adds one re-encoded crop (+576 tokens).

**No strategy shows an accuracy improvement over the full-token model that we can claim.** On VQAv2, HT (144 tokens) beats random selection of 144 tokens.

**The two datasets are not directly comparable:** they use different relevance scores (VizWiz: original `S`; VQAv2: `S_clearclip`), questions, prompts and sample sizes.

## VQAv2 (validation questions on COCO images), final split

![VQAv2 results](figures_ht_sr_hrr/vqav2_ht_sr_hrr.png)

Primary set: 12,654 questions, 2,408 images (nine previously viewed images left out). All images: 12,697 questions, 2,417 images.

| Arm | VQA accuracy (%) | vs full tokens, points [95% CI] | Evaluation status |
|---|---|---|---|
| Full tokens (576) | 75.23 | - | reference |
| **HT** (144, `S_clearclip`) | 73.07 | -2.15 [-2.60, -1.71] | approved final run (this comparison exploratory) |
| control: random 144 (3 seeds) | 70.87 | -4.36 [-4.80, -3.92] | approved final run (this comparison exploratory) |
| **SR** (576) | 74.87 | -0.36 [-0.63, -0.09] | post-hoc, exploratory |
| **HRR** (576 + crop) | 74.87 | -0.35 [-0.77, +0.06] | post-hoc, exploratory |

* **HT:** the pre-declared primary test was HT against random 144: **+2.20 points [1.71, 2.69]**. Its comparison with full tokens is exploratory; HT is lower.
* **SR:** slightly below full tokens (interval excludes zero, unadjusted). No improvement.
* **HRR:** no detectable difference from full tokens, at twice the visual tokens. No improvement.
* SR and HRR were designed and run **after** the final results had been seen. They are not confirmation. Their higher accuracy than HT is not a like-for-like comparison, because they use more tokens.

Run fingerprints: HT and controls `cff500866b3eeb657e435363683470a4cba1b84b66fb1c8b1332d6939e208f3a`; SR and HRR `f6a7f213cbe082af581b737554453353d10ee31e34490d826b0cb4f38cc3f1ce`.
Details: [final report](vqav2/final_report.md), [SR/HRR report](vqav2/posthoc_sr_hrr/POSTHOC_SR_HRR_REPORT.md), [protocol](../docs/VQAV2_EVAL_PROTOCOL.md).

## VizWiz, tuning indices 0-999 (exploratory)

![VizWiz results](figures_ht_sr_hrr/vizwiz_ht_sr_hrr.png)

1,000 samples, 552 answerable, 448 annotated unanswerable. One run per strategy, no confidence intervals recorded, parameters untuned. Held-out indices (3800 and above) were not used.

| Arm | All (%) | Answerable only (%) | Annotated unanswerable (%) | Answered "unanswerable" (%) |
|---|---|---|---|---|
| Full tokens (576) | 58.58 | 45.18 | 75.09 | 53.6 |
| **HT** (144) | 63.09 | 44.02 | 86.58 | 69.3 |
| control: random 144 (3 seeds) | 63.26 | 43.39 | 87.75 | 69.8 |
| **SR** (576) | 57.20 | 45.25 | 71.92 | 51.5 |
| **HRR** (576 + crop) | 55.16 | 41.52 | 71.96 | 50.2 |
| control: centre crop | 56.34 | 42.23 | 73.73 | 52.1 |
| control: random crop (3 seeds) | 57.05 | 42.66 | 74.79 | 54.0 |

* **HT:** higher overall accuracy than full tokens, but it comes with answering "unanswerable" much more often; answerable-only accuracy is lower, and random selection behaves about the same.
* **SR:** about equal to full tokens on answerable questions, lower overall.
* **HRR:** lower than full tokens on both, and below its own crop controls.

Run fingerprints: HT `a32bac83e83a75a0cf5c4d0c33878bbcf616a16889da1ae1b630de39ecaea165`; SR `7ddafc9f8be57daf15882191d322d1e2a33ee48b860baee788d2bc4439412f06`; HRR `996e09d23ae05dfc842e34f715184e3de7ed347608aea8bbc0a8a0debdb267a6`.
Configurations: `configs/experiments/vizwiz_{ht,sr,hrr}.yaml`. Original summaries: `experiments/vizwiz/{ht,sr,hrr}/summary.json`.

## What is and is not in this publication

* Aggregate results, configurations, fingerprints and approval records only. Per-question predictions and logs are not included.
* Files named `*.public.*` are redacted copies (local paths, approver identity and git file lists removed); each JSON copy records the SHA-256 of its original. Where a report names `final_freeze.json` or `metadata.json`, the redacted copy is the one published here.
* **The VQAv2 evaluation code is not in this branch**, so the VQAv2 results cannot be re-run from it. Links in the reports to unpublished files will not resolve.
