# Workflows and analysis records

## Choose a workflow

| File in model_code/ | What it does |
|---|---|
| Knee_OA_Study.ipynb | Historical primary GPU pipeline for full/subset ResNet-18, frozen Qwen prompts, the LoRA adapter and seven planned analyses. The CPU notebook is the entry point for the corrected statistical tables. |
| Knee_OA_Study_Prospective_GPU.ipynb | Rerun workflow incorporating corrected tie handling and improved training instrumentation. Measurements from a new fit are separate from the recorded study. |
| Knee_OA_EfficientNetV2S_Step_by_Step.ipynb | Additional EfficientNet development and fitting workflow. |
| Knee_OA_EfficientNetV2S_Frozen_Test.ipynb | Original post hoc evaluation on the fixed held-out test cases. |
| EfficientNet_Original_CUDA_Replay.ipynb | Replay from an image input and the original hash-matched checkpoint with CUDA mixed precision. |
| Knee_OA_InternVL35_Development_Pilot.ipynb | Historical development pilot with two prompts and parsed responses. |
| InternVL35_Pinned_Development.ipynb | Development workflow with a pinned model configuration. |
| MedGemma15_Original_Legacy50.ipynb | Recovered historical workflow for the legacy 50-case study. |
| MedGemma15_Legacy50_Replay.ipynb | Reproduce the legacy 50-case conditions for comparison. |
| MedGemma15_Knee_OA_Pilot50.ipynb | Additional pilot workflow. Consult the input-format and archived-results notes before interpreting a new run. |
| MedGemma15_Pinned_Native50.ipynb | Corrected native-input workflow for a new 50-case run. The archived results cover five corrected-format development cases. |
| Knee_OA_MedGemma_Qwen_Diagnose_and_Repair.ipynb | Five-case comparison of candidate scores, written responses and input formats for the two model families. |

These GPU notebooks include workflow-specific setup and configuration. Run one workflow in its own session. Where a model requires approval, obtain access from its provider and use a Kaggle secret or an environment variable in that session. The source distribution contains no login token.

## Accessing case-level material

The reporting notebook stores compact input records in a checksummed payload. From the repository root, this command expands the underlying study architecture and restores the complete fields needed by optional model replays:

```bash
python scripts/extract_study_records.py runs/study --full-manifest
```

Use a new output directory. Compact statistical inputs can also be extracted without the flag. The optional GPU workflows use the extracted study directory (or a Kaggle input with its contents) and the original image tree. When automatic discovery finds several copies, set the workflow's displayed path configuration. The directory-based workflows support `KNEE_OA_STUDY_PATH` and `KNEE_OA_DATA_ROOT`. Model-specific replay instructions and checkpoint names are in [the image replay guide](raw-replay.md).

| Record | Interpretation |
|---|---|
| audit/manifest.csv in the extracted study | Public image identifiers, reference grades, split membership and group information. Full restoration is needed for workflows that check the original file hashes. |
| predictions/*.jsonl | One row per case for a fixed configuration, cohort and input condition. The original, perturbed and control versions of a knee can appear in different files. Frozen VLM scores use five candidate grade tokens. |
| protocol/ | Fixed prompts, demonstration choices, model revision, calibration parameters and workflow settings. |
| logs/ | Recorded fitting, diagnostic or timing events. The fitting logs use the historical timer definitions. |
| tables/ in results/ | Core question-by-question export. A row is identified by its configuration, comparison or operating point. |
| additional_models/tables/ in results/ | Test, development, balanced pilot and diagnostic outcomes with explicit cohort and output rule. |

All retained grades are integers 0–4. Exact accuracy gives equal cost to any incorrect grade. QWK gives larger discrepancies more weight. A large error has absolute grade distance of at least two. The 1,656 test knees form 828 bilateral source records, which remain together in the bootstrap. The 50-knee balanced development pilot contains ten knees per grade and belongs to a different case distribution.

## What was replayed

The main CPU run recomputes statistical results from archived predictions and exports the corrected tables and plots. The earlier raw-image check independently matched all 3,312 held-out ResNet grades from two original checkpoints. EfficientNet CPU half-precision replay matched 1,655/1,656 original CUDA test grades; CPU full precision matched 1,637. Full quantized GPU reruns of every Qwen, InternVL and MedGemma condition are separate optional experiments. The audit identifies the available evidence for each.

## Disclosure of computational assistance

OpenAI's ChatGPT/Codex assisted in auditing analysis code, correcting tie handling in secondary statistical tests and checking results against archived predictions. The input controls replace a complete radiograph for a case. In the 100-case control subset, the five-candidate scores could change while the selected grade remained KL2.

## Provenance of this software edition

The historical workflow copies preserve the model logic and are edited for portability and anonymous review. The notebooks' execution outputs and personal environment metadata were cleared. Source references inside the canonical reporting notebook were updated consistently with the distributed workflow files. Data-provider citations, third-party notices and public image identifiers were retained. Checksums for these edited software files identify this distribution. Source-data identifiers and checksum records identify the original archived evidence.

The default CPU statistic and chart cells can run without a network connection. When using the local runner, `KNEE_OA_OUTPUT_DIR` directs both exported model code and the results ZIP to the new output directory. The cells use their normal Kaggle working directory when that setting is absent.
