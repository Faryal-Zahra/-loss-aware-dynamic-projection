# VQAv2 evaluation protocol (PROPOSAL, not yet frozen)

Nothing here has been run on a model. Each GPU step needs its own approval.

## Question and data
Which token-ranking signal keeps the most VQA accuracy at 144 of 576 visual tokens?

- VQAv2 validation questions on images of the approved COCO diagnostic 10k (`research/vqav2_split_manifest/`).
- Development: 500 images, 2,665 questions. Final: 2,417 images, 12,697 questions.
- Primary final analysis: 2,408 images, 12,654 questions (nine viewed images left out, `vqav2/final_exclusions.json`).
- Each split has its own record file, `data/vqav2/splits/<split>/records.json` (ignored by Git), pinned by sha256 in `vqav2/data.py`.

## Data isolation
- The combined VQAv2 files are read only by the one-time builder `scripts/build_vqav2_splits.py`, which verified that the splits share no image
  or question and are complete, for exactly the pinned bytes (`vqav2/split_attestation.json`).
- A **development** run has paths to its record file and its two CSVs only. It opens no final file, no combined file, no exclusion list and no
  attestation, and its fingerprint holds no final hash. Before any dataset file is opened, `vqav2/isolation.py` refuses every other file under
  `data/vqav2/`, `data/coco/`, `data/_zips/` and the split-manifest folder, plus `vqav2/final_exclusions.json`. The only images that become
  readable are the selected ones.
- A **final** run builds its fingerprint from the pinned values and the exclusion list's hash, without opening final records or CSVs. It opens
  them only after the freeze file is accepted, then checks them against the same pins. A final dry run opens none.

**Limits.** The block is a Python audit hook: a safety net against mistakes in our code, not an operating-system security boundary. It does not
see reads by native libraries or other processes (git, a shell, search tools) or hard links elsewhere, does not block listing or stat calls, and
code in the same process can leave it. The combined files, which hold final records, are still on disk. Enforcement would need file permissions.
Source code holds the pinned hashes of both splits (no content).

## Arms
`baseline` (576), `random` (seeds 0, 1, 2, averaged per question), `centre`, `contrast`, `L`, `R`, `R_clearclip`, `S`, `S_clearclip`.
Development also runs `identity` (576 tokens through the pruned-token path). All pruned arms: 144 tokens, original positions.
Same prompt and greedy decoding (16 new tokens) for all. L+R weights 0.5 / 0.5 (not tuned). `L` keeps the HIGHEST-loss patches.

Prompt: `USER: <image>\n{question} Answer the question using a single word or phrase. ASSISTANT:`

## Scores
- Primary: official VQAv2 normalisation applied to every question, soft accuracy over 10 answers.
- Sensitivity: the strict behaviour of the official code (raw string comparison when all 10 answers are identical).

## Analysis (`configs/vqav2/analysis_plan.yaml`)
- Paired per-question differences; the image is the resampling unit.
- 95% percentile bootstrap interval; two-sided sign-flip p-value over images; 10,000 resamples, fixed seed.
- **Primary comparison:** `S_clearclip - random`, alpha 0.05.
- **Secondary (one family, Holm-adjusted):** `S_clearclip` vs `centre`, `L`, `R_clearclip`; `L` vs `random`, `contrast`.
- The secondary intervals are not adjusted for multiplicity.
- Accuracy by answer type is descriptive only.
- Errors or out-of-memory rows are never dropped: they are retried until the run is complete, and the analysis refuses otherwise.

## Order of work
1. Smoke test (20 development images). Checks only: no error rows, `identity` answers equal `baseline`, short answers,
   memory within the card. No method decision is taken from it.
2. Development run. Allowed: bug fixes, checking the full-token accuracy is plausible, the choice of primary relevance map,
   and estimating the smallest detectable difference. Report every configuration tried.
3. Freeze: commit the code, fix the plan and configs, run the final dry run, and write the freeze file by hand:
   `{"split": "final", "run_fingerprint": "<from --dry-run>", "approved_by": "<name>", "approved_on": "<date>"}`
4. One final run, one analysis. Do not read `results.jsonl` before `DONE` exists. Later analyses are labelled exploratory.

## Limits on claims
- The images are held out from the reconstructor's training only. LLaVA-1.5 trained on COCO train2017 and on VQAv2 data.
- The arms remove tokens after the connector. They rank signals for token selection; they do not show what the connector lost.
- No claim about VizWiz or other datasets.

## Not yet covered
- No blank-image (question-only) control.
- "Run once" is a rule: the guard checks the fingerprint, not how many times an approval has been used.
- Final accuracy is hidden from the console and log, but it is in `results.jsonl` while the run proceeds.
