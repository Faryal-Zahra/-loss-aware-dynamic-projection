# VQAv2 final evaluation (2026-12-09)

Run `results/vqav2/vqav2_final`, fingerprint `cff500866b3eeb65...`, LLaVA-1.5-7B, 144 of 576 visual tokens (baseline: all 576).
Approval: `final_freeze.json` (authorised by the user in the session; written by Claude Code). `final_not_started.md` is superseded.

## Completeness
139,667 of 139,667 rows `ok` (11 slots x 12,697 questions, 2,417 images). Every manifest question present once per slot; no duplicates, errors,
out-of-memory or interruption (no resume needed). Final has no `identity` slot; that check passed in development (2,665 of 2,665).
Runtime 7.3 h. Peak GPU memory 13,961 MiB allocated, 14,158 MiB reserved. Median generation time: 321 ms baseline, 134-139 ms pruned
(excludes the time to compute the token scores).

## Accuracy (%)
Primary = 2,408 images / 12,654 questions (nine viewed images left out). All = 2,417 / 12,697. Strict = the official code's scoring behaviour.

| Slot | Primary | Strict | yes/no | number | other | All | All strict |
|---|---|---|---|---|---|---|---|
| baseline | 75.23 | 49.87 | 90.60 | 54.48 | 69.74 | 75.20 | 49.85 |
| random_s0 | 70.82 | 46.91 | 86.66 | 49.93 | 65.02 | 70.79 | 46.89 |
| random_s1 | 70.93 | 47.07 | 86.78 | 49.95 | 65.16 | 70.89 | 47.04 |
| random_s2 | 70.86 | 46.92 | 86.64 | 50.49 | 64.96 | 70.84 | 46.91 |
| centre | 63.09 | 42.29 | 78.69 | 45.01 | 56.67 | 63.05 | 42.26 |
| contrast | 68.82 | 45.99 | 84.45 | 49.61 | 62.70 | 68.79 | 45.96 |
| L | 71.63 | 47.63 | 86.89 | 50.38 | 66.37 | 71.60 | 47.60 |
| R | 48.03 | 32.18 | 70.90 | 25.41 | 37.47 | 48.03 | 32.19 |
| R_clearclip | 71.47 | 47.25 | 88.34 | 51.41 | 64.67 | 71.44 | 47.22 |
| S | 63.05 | 42.40 | 80.44 | 38.44 | 57.18 | 63.05 | 42.39 |
| S_clearclip | 73.07 | 48.53 | 87.96 | 52.98 | 67.76 | 73.05 | 48.52 |

## Planned comparisons (points, 95% image-level bootstrap; Holm across the five secondary tests)
| Comparison | Primary | Holm p | Strict score | Holm p | All images | Holm p |
|---|---|---|---|---|---|---|
| **S_clearclip - random (primary test)** | +2.20 [1.71, 2.69], p=0.0001 | - | +1.57 [1.14, 1.98] | - | +2.21 [1.71, 2.71] | - |
| S_clearclip - centre | +9.98 [9.18, 10.78] | 0.0005 | +6.24 [5.63, 6.84] | 0.0005 | +10.00 [9.21, 10.78] | 0.0005 |
| S_clearclip - L | +1.44 [0.99, 1.90] | 0.0005 | +0.91 [0.53, 1.29] | 0.0005 | +1.45 [1.00, 1.91] | 0.0005 |
| S_clearclip - R_clearclip | +1.60 [1.14, 2.06] | 0.0005 | +1.28 [0.89, 1.66] | 0.0005 | +1.61 [1.15, 2.07] | 0.0005 |
| L - random | +0.76 [0.23, 1.29] | 0.0048 | +0.66 [0.22, 1.10] | 0.003 | +0.76 [0.21, 1.30] | 0.0062 |
| L - contrast | +2.80 [2.18, 3.44] | 0.0005 | +1.63 [1.12, 2.16] | 0.0005 | +2.81 [2.18, 3.45] | 0.0005 |

## Each arm against baseline and random (exploratory, unadjusted; random = mean of 3 seeds)
| Arm | Primary vs baseline | Primary vs random | All vs baseline | All vs random |
|---|---|---|---|---|
| random | -4.36 [-4.80, -3.92] | - | -4.36 [-4.80, -3.92] | - |
| centre | -12.13 [-12.91, -11.36] | -7.78 [-8.51, -7.06] | -12.15 [-12.92, -11.37] | -7.79 [-8.50, -7.07] |
| contrast | -6.40 [-7.00, -5.82] | -2.05 [-2.63, -1.49] | -6.41 [-7.01, -5.82] | -2.05 [-2.63, -1.49] |
| L | -3.60 [-4.12, -3.07] | +0.76 [0.23, 1.29] | -3.60 [-4.14, -3.08] | +0.76 [0.21, 1.30] |
| R | -27.20 [-28.12, -26.28] | -22.84 [-23.70, -21.99] | -27.18 [-28.10, -26.28] | -22.82 [-23.67, -21.96] |
| R_clearclip | -3.75 [-4.27, -3.24] | +0.60 [0.06, 1.13] (p=0.030) | -3.76 [-4.26, -3.26] | +0.60 [0.07, 1.13] (p=0.028) |
| S | -12.17 [-12.87, -11.46] | -7.82 [-8.49, -7.15] | -12.15 [-12.87, -11.45] | -7.79 [-8.46, -7.11] |
| S_clearclip | -2.15 [-2.60, -1.71] | +2.20 [1.71, 2.69] | -2.15 [-2.60, -1.71] | +2.21 [1.71, 2.71] |

## Limits
- One model, one token budget (144), COCO images only; no blank-image control, so the share answerable from the question alone is unknown.
- The code was not committed when the run was frozen (the fingerprint pins its contents).
- The final set has now been used. Any later change chosen with these numbers in view cannot be confirmed on it.
