# Post-hoc SR and HRR evaluation on the VQAv2 final split (S_clearclip)

**POST-HOC, EXPLORATORY.** The VQAv2 development and final results had already been viewed before this run was designed. Nothing here is independent confirmation, nothing was tuned, and every p-value in this report is **unadjusted** for multiple comparisons.

Report path: `results/vqav2/posthoc_sr_hrr/POSTHOC_SR_HRR_REPORT.md` · numbers come from `results/vqav2/posthoc_sr_hrr/posthoc_analysis.json` (written by `scripts/analyze_posthoc_sr_hrr.py`), `summary.json`, `metadata.json` and `results/vqav2/vqav2_final/summary.json`. No existing result, frozen configuration or HT output was modified.

## 1. Bottom line

* **SR and HRR do not improve accuracy over the full-token baseline.** Primary accuracy: baseline 75.23, SR 74.87, HRR 74.87.
* SR − baseline is below zero, with an interval that excludes zero before any multiplicity adjustment. HRR − baseline has an interval that includes zero. Neither is an improvement.
* Both arms use **more tokens than the 144-token HT arms**, so their advantage over random and over HT S_clearclip is **not** a like-for-like selector comparison (section 9, limitation 2).
* HRR doubles the visual tokens and about doubles generation time; SR costs about the same as the baseline.

## 2. Configuration (exact)

Config file: `configs/vqav2/posthoc_sr_hrr.yaml` (sha256 `fd5a60b05cefcb88fbc85fd48d2c138e3e0ba23d6874186f871e28315f5b2898`).

| Item | Value |
|---|---|
| Dataset / split | VQAv2 validation questions on the approved COCO diagnostic-10k images, **final** split, `select: all`, prompt `vqav2_short` |
| Questions | 12697 per arm (all selected); 2 arms; 25394 result rows; all 25,394 rows have status `ok`; duplicate (arm, question) rows: 0 |
| Images | 2,417 (all); primary analysis leaves out 9 viewed images (476005, 90138, 316323, 304165, 567253, 210221, 170038, 536168, 139007) → 12654 questions over 2,408 images |
| Score map | `S_clearclip` (stored in `scores.extra`), swapped into S for SR and HRR only, by `vqav2/posthoc.py` (`score_map` key); `src/` untouched |
| SR | `soft_reweight`, form `amplify`, γ = 0.5, all 576 tokens, `renorm_mean_norm` false, no `w_min` |
| HRR | `highres_reencode`, `crops: 1`, `region: densest`, window 12×12 on a 24×24 grid (patch 14), margin 0, +576 crop tokens (1,152 total) |
| SR / HRR parameters | The existing ones (same as `configs/experiments/vizwiz_sr.yaml` and `vizwiz_hrr.yaml`); none tuned |
| Model | `llava-hf/llava-1.5-7b-hf`, fp16; CLIP `ViT-L-14-336-quickgelu` (openai) |
| g_phi checkpoint | `checkpoints/recon_paper_10k_mlp3_paper/best.pt` sha256 `30d42295b0dd01784bab0c86fa2d28a9a72a100edd41648b3913345b918e451b`; `norm_stats.pt` `166d050123f659ffc244f1c7d9a4355398d198b1e03bbd57900a6b605338ceeb` |
| Generation | greedy, `max_new_tokens` 16, prompt `USER: <image> {q} Answer the question using a single word or phrase. ASSISTANT:` |
| Scorer | `vqav2-official-normalisation-always-v1` (official normalisation applied to every question, "primary"); "strict" = the official code's literal behaviour |
| Environment | Python 3.10.22, torch 2.11.0+cu128, transformers 4.46.3, numpy 1.26.4, open_clip 4.2.2, timm 1.0.31 |
| GPU | RTX A4000 16 GB |

## 3. Fingerprints and guards

| Item | Value |
|---|---|
| This run's fingerprint | `f6a7f213cbe082af581b737554453353d10ee31e34490d826b0cb4f38cc3f1ce` |
| Freeze file | `results/vqav2/posthoc_sr_hrr_freeze.json` names exactly that fingerprint; its note says POST-HOC, EXPLORATORY; the file was written by Claude Code at the user's request (the approver text in the file says so) |
| Final run it is compared with | `results/vqav2/vqav2_final`, fingerprint `cff500866b3eeb657e435363683470a4cba1b84b66fb1c8b1332d6939e208f3a` |
| Records / images CSV / questions CSV sha256 | `92dbf672959cec987c196d797364c665fc09ee710967512713391153900c2086` / `37dd5ec36aaf09e9123a6f63eb9c5600e3d5aed51e41baad22dc59bcc45ef335` / `dc34807760e7c9ffcfa668d0a0f961b32244cd516719f4b5c355a33b810e6db3` |
| Sample indices sha256 | `fa00d916872f32c282cf751b5940d8083296b12dd6daf22c7bd010901dc6d9b4` |
| Analysis plan sha256 | `fb9d341ae4bcc69f9d15427837670857912064407be95ff136838d634317e86a` |
| Exclusions sha256 | `832174d785a6f4bff43e1046b2b8d831da901903496061ff79660cd1f25f5e66` |
| Base config sha256 | `40e4a0bdd14740dd15aea1353847704eeda634cebc782b2428b266f2bff9a756` |

Run history: the process was stopped twice when the working session ended (after 6,708 and then about 8,962 completed questions). Each time the stale lock file was removed after confirming that the owning process no longer existed, and the run was resumed with `--resume` under the **same fingerprint**. The runner's resume guard accepts only an identical fingerprint. The final state is `finished: complete; 12697/12697 questions complete`.

## 4. Evaluation protocol

* Same LLaVA-1.5-7B, prompt, VQAv2 scorer, greedy decoding and settings as the completed HT final run; SR and HRR replace only the token strategy.
* Paired by question with the existing `vqav2_final` rows; confidence intervals are image-level paired bootstrap (10,000 resamples, seed 20261208, alpha 0.05, from `configs/vqav2/analysis_plan.yaml`).
* "Random" is the per-question mean of the three random seeds (144 tokens).
* **p-values:** the smallest value the 10,000-resample method can report is 0.0001. Where a table shows 0.0001, read it as "below the resolution of the method". **All p-values are unadjusted. No Holm correction was applied to this exploratory run.** The planned Holm-adjusted comparisons of the final run are in `results/vqav2/final_report.md` and are not repeated here.
* Primary set = 12,654 questions (nine viewed images excluded); all-image set = 12,697.

## 5. Accuracy (VQAv2 soft accuracy, %)

### 5.1 Primary set (12654 questions, 2408 images)

| Arm | Accuracy |
|---|---|
| baseline (576 tokens) | 75.23 |
| random, mean of 3 seeds (144) | 70.87 |
| HT S_clearclip (144) | 73.07 |
| **SR** S_clearclip, amplify γ=0.5 (576) | 74.87 |
| **HRR** densest 12×12, +576 crop tokens (1,152) | 74.87 |
| HT L only (144) | 71.63 |
| HT R_clearclip only (144) | 71.47 |
| HT centre prior (144) | 63.09 |

Paired differences (percentage points; **p unadjusted**):

| Comparison | Difference (points) | 95% CI | Unadjusted p |
|---|---|---|---|
| SR − baseline | -0.36 | [-0.63, -0.09] | 0.0095 |
| SR − random (3-seed mean) | +4.00 | [+3.54, +4.45] | 0.0001 |
| SR − HT S_clearclip | +1.80 | [+1.32, +2.28] | 0.0001 |
| HRR − baseline | -0.35 | [-0.77, +0.06] | 0.0942 |
| HRR − random (3-seed mean) | +4.00 | [+3.50, +4.49] | 0.0001 |
| HRR − HT S_clearclip | +1.80 | [+1.30, +2.30] | 0.0001 |
| SR − HRR | -0.00 | [-0.42, +0.42] | 0.9830 |

### 5.2 All-image set (12697 questions, 2417 images)

| Arm | Accuracy |
|---|---|
| baseline (576 tokens) | 75.20 |
| random, mean of 3 seeds (144) | 70.84 |
| HT S_clearclip (144) | 73.05 |
| **SR** S_clearclip, amplify γ=0.5 (576) | 74.84 |
| **HRR** densest 12×12, +576 crop tokens (1,152) | 74.86 |
| HT L only (144) | 71.60 |
| HT R_clearclip only (144) | 71.44 |
| HT centre prior (144) | 63.05 |

| Comparison | Difference (points) | 95% CI | Unadjusted p |
|---|---|---|---|
| SR − baseline | -0.36 | [-0.63, -0.10] | 0.0072 |
| SR − random (3-seed mean) | +4.00 | [+3.55, +4.45] | 0.0001 |
| SR − HT S_clearclip | +1.79 | [+1.33, +2.27] | 0.0001 |
| HRR − baseline | -0.34 | [-0.76, +0.07] | 0.1038 |
| HRR − random (3-seed mean) | +4.02 | [+3.53, +4.51] | 0.0001 |
| HRR − HT S_clearclip | +1.81 | [+1.32, +2.30] | 0.0001 |
| SR − HRR | -0.03 | [-0.44, +0.40] | 0.9073 |

### 5.3 Strict official-code scoring (sensitivity)

Case-sensitive literal behaviour when all ten answers agree; absolute levels are lower for every arm (baseline 49.87), which is why comparisons are paired.

Primary set:

| Arm | Accuracy |
|---|---|
| baseline (576 tokens) | 49.87 |
| random, mean of 3 seeds (144) | 46.97 |
| HT S_clearclip (144) | 48.53 |
| **SR** S_clearclip, amplify γ=0.5 (576) | 49.60 |
| **HRR** densest 12×12, +576 crop tokens (1,152) | 49.72 |
| HT L only (144) | 47.63 |
| HT R_clearclip only (144) | 47.25 |
| HT centre prior (144) | 42.29 |

| Comparison | Difference (points) | 95% CI | Unadjusted p |
|---|---|---|---|
| SR − baseline | -0.27 | [-0.52, -0.03] | 0.0287 |
| SR − random (3-seed mean) | +2.63 | [+2.25, +3.01] | 0.0001 |
| SR − HT S_clearclip | +1.06 | [+0.66, +1.48] | 0.0001 |
| HRR − baseline | -0.15 | [-0.51, +0.21] | 0.4154 |
| HRR − random (3-seed mean) | +2.75 | [+2.34, +3.17] | 0.0001 |
| HRR − HT S_clearclip | +1.18 | [+0.75, +1.63] | 0.0001 |
| SR − HRR | -0.12 | [-0.49, +0.24] | 0.5036 |

All-image set:

| Arm | Accuracy |
|---|---|
| baseline (576 tokens) | 49.85 |
| random, mean of 3 seeds (144) | 46.95 |
| HT S_clearclip (144) | 48.52 |
| **SR** S_clearclip, amplify γ=0.5 (576) | 49.57 |
| **HRR** densest 12×12, +576 crop tokens (1,152) | 49.71 |
| HT L only (144) | 47.60 |
| HT R_clearclip only (144) | 47.22 |
| HT centre prior (144) | 42.26 |

| Comparison | Difference (points) | 95% CI | Unadjusted p |
|---|---|---|---|
| SR − baseline | -0.28 | [-0.52, -0.04] | 0.0257 |
| SR − random (3-seed mean) | +2.63 | [+2.24, +3.01] | 0.0001 |
| SR − HT S_clearclip | +1.05 | [+0.65, +1.46] | 0.0001 |
| HRR − baseline | -0.13 | [-0.49, +0.22] | 0.4577 |
| HRR − random (3-seed mean) | +2.77 | [+2.36, +3.18] | 0.0001 |
| HRR − HT S_clearclip | +1.20 | [+0.77, +1.62] | 0.0001 |
| SR − HRR | -0.14 | [-0.49, +0.21] | 0.4387 |

## 6. Comparison with the baseline and the existing HT results

* **vs baseline:** SR -0.36 [-0.63, -0.09]; HRR -0.35 [-0.77, +0.06] (primary). **No arm exceeds the baseline.**
* **vs the existing HT S_clearclip arm** (144 tokens, existing result, not re-run): SR +1.80, HRR +1.80 points. HT S_clearclip itself was 73.07 against the baseline 75.23 (final run, `results/vqav2/final_report.md`).
* **SR vs HRR:** -0.00 [-0.42, +0.42]: not distinguishable.
* These comparisons are **not equal-budget**: see section 9, limitation 2.

## 7. Answer-type results

**UNPLANNED SUBGROUP ANALYSIS.** The analysis plan did not pre-specify answer-type comparisons for SR or HRR. The table below gives point estimates only; **no confidence intervals or p-values were computed for these subgroup differences**, and none should be inferred. Question counts (primary set): yes/no 4645, number 1800, other 6209.

Primary set, accuracy by answer type (%):

| Arm | yes/no | number | other |
|---|---|---|---|
| baseline (576 tokens) | 90.60 | 54.48 | 69.74 |
| random, mean of 3 seeds (144) | 86.69 | 50.13 | 65.05 |
| HT S_clearclip (144) | 87.96 | 52.98 | 67.76 |
| **SR** S_clearclip, amplify γ=0.5 (576) | 90.38 | 53.91 | 69.34 |
| **HRR** densest 12×12, +576 crop tokens (1,152) | 90.19 | 55.58 | 69.01 |
| HT L only (144) | 86.89 | 50.38 | 66.37 |
| HT R_clearclip only (144) | 88.34 | 51.41 | 64.67 |
| HT centre prior (144) | 78.69 | 45.01 | 56.67 |

Observations (descriptive only): on yes/no, SR and HRR sit slightly under the baseline; on **number**, HRR's point estimate (55.58) is above the baseline's (54.48) while SR's (53.91) is below it; on other, both are slightly under. The number subgroup is the smallest (1800 questions) and no interval is available, so treat it only as a lead for a future pre-registered test, not as a finding.

## 8. Runtime and GPU memory

Medians exclude the 2 warm-up questions. Peak allocated / reserved are the maxima over the run. "Score" is the scoring pass (not run for the baseline).

| Arm | Visual tokens | Prompt tokens | Gen median (ms) | Gen mean (ms) | Gen p95 (ms) | End-to-end median (ms) | Score median (ms) | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| baseline (final run) | 576 | 606 | 320.6 | 331.7 | 420.4 | 320.6 | — | 13960.7 | 14158 |
| HT S_clearclip (final run) | 144 | 174 | 135.4 | 160.2 | 240.7 | 231.4 | 88.14 | 13703.2 | 14158 |
| SR (this run) | 576 | 606 | 306.3 | 314.5 | 402.7 | 383.9 | 78.22 | 13956.2 | 14646 |
| HRR (this run) | 1152 | 1182 | 596.9 | 609.9 | 698.2 | 676.5 | 78.22 | 14302.0 | 14646 |

* HRR roughly doubles generation time against the baseline (596.9 ms vs 320.6 ms) and uses 1,152 visual tokens. SR's generation time is about the same as the baseline's.
* The scoring pass took a median of 78.22 ms in this run and 88.14 ms in the final run. The two runs were executed in separate sessions, so latencies are **not strictly comparable across runs**; the final-run figures are shown only for context.
* GPU memory: SR's peak allocation is within the baseline's range; HRR's is higher. The reserved-memory ceiling in this run (14646 MiB for both arms) is higher than in the final run (14158 MiB); the cause of the difference between the runs was not investigated.

## 9. Limitations

1. **Post-hoc and exploratory.** Run after the development and final VQAv2 results were seen; not independent confirmation. No multiplicity adjustment; all p-values unadjusted.
2. **Unequal token budgets.** SR keeps 576 tokens and HRR 1,152, against 144 for the HT arms and random. Differences against random and HT S_clearclip mostly reflect the token budget, not selector quality. The only like-for-like reference for SR/HRR is the 576-token baseline.
3. **No improvement over the baseline.** SR is below it; HRR is not distinguishable from it and costs about twice the tokens and generation time.
4. **SR is largely a rescale.** `LADP_ROOT_CAUSE_REPORT.md` section 6.2 reports that the LLM's input RMSNorm cancels most of a per-token embedding scale at layer 0 (difference about 1.6e-5), and S is not centred, so with γ = 0.5 every token is scaled up. This report did not re-test that mechanism on VQAv2, and the small SR − baseline gap should not be given a mechanism.
5. **Unplanned subgroup analysis** (section 7): point estimates only.
6. **Single run per arm, one model, one dataset.** No repeated runs and no other models or datasets.
7. **Nine images were viewed** before the split existed; they are left out of the primary set and kept in the all-image set (results are the same to within 0.03 points for SR and HRR − baseline differences).
8. **Absolute accuracy depends on the scorer** (strict scoring gives lower levels for every arm).
9. **LLaVA's own training data** includes COCO images and VQAv2 training questions; image-level exposure to these evaluation images cannot be checked here. It affects every arm equally.
10. The isolation hook that guards the final split is a Python-level guard, not an operating-system boundary (`docs/VQAV2_EVAL_PROTOCOL.md`).

## 10. Files

* Run output: `results/vqav2/posthoc_sr_hrr/` (`results.jsonl`, `results.csv`, `samples.csv`, `summary.json`, `metadata.json`, `run.log`, `posthoc_analysis.json`, `DONE`)
* Freeze file: `results/vqav2/posthoc_sr_hrr_freeze.json`
* Config: `configs/vqav2/posthoc_sr_hrr.yaml`; analysis: `scripts/analyze_posthoc_sr_hrr.py`; wrapper: `vqav2/posthoc.py`; tests: `tests/test_vqav2_posthoc.py`
* Final run and report it builds on: `results/vqav2/vqav2_final/`, `results/vqav2/final_report.md`
