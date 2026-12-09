# Radiographic grading of knee osteoarthritis

Attributed release. This repository reproduces a retrospective comparison of a compact vision–language model and a supervised CNN on a public five-grade Kellgren–Lawrence (KL) benchmark. The main notebook runs offline on CPU from archived case-level predictions. It recreates the seven research-question analyses and the additional model comparisons. Separate workflows cover image-level checks, fitting and inference.

## Primary finding

On 1,656 held-out knees from 828 bilateral source records, frozen Qwen2.5-VL-3B-Instruct with the minimal prompt assigned KL2 throughout. Full-training ResNet-18 achieved quadratic weighted kappa (QWK) of 0.7422. The prespecified paired difference, Qwen minus ResNet, was −0.7422 (95% group-bootstrap interval −0.7694 to −0.7125).

| Model or configuration | Cohort | QWK | Interpretation |
|---|---:|---:|---|
| Qwen2.5-VL-3B, frozen minimal prompt | 1,656 test knees | 0.0000 | Primary comparison, 447 exact grades |
| Full-training ResNet-18 | 1,656 test knees | 0.7422 | Primary comparison, 1,028 exact grades |
| Qwen LoRA at the 20% label budget | 1,656 test knees | 0.1382 | Same downstream training cases as subset ResNet |
| Subset ResNet-18 at the 20% label budget | 1,656 test knees | 0.5535 | 674 exact grades compared with 673 for LoRA |
| EfficientNetV2-S | 1,656 test knees | 0.8144 | Post hoc comparison, original CUDA inference |
| InternVL3.5-4B and MedGemma 1.5 4B | Development pilots | See pilot tables | InternVL used two prompts. MedGemma's legacy 50-case run and corrected five-case diagnostic used different input formats. |

## Run on Kaggle

1. Import [the five-model notebook](notebooks/Knee_OA_Five_Models.ipynb) into a Python Kaggle notebook.
2. Select **Accelerator → None**. The default statistical analysis needs no data attachment, model weights, login token or internet access.
3. Choose **Save Version → Save & Run All**. Allow **10–30 minutes** plus session startup. Download `Knee_OA_Thesis_Results.zip` from the output. The archive contains 27 CSV tables, 25 PDF figures, a caption index and a run receipt.

## Run locally

From the repository root, use 64-bit Python 3.12. To verify the delivered files, run the first command below. It uses only Python's standard library. The subsequent commands run all statistical notebook cells in a fresh directory, without training or GPU inference.

```bash
python scripts/verify_release.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The replay prints the results path under `build/`. To choose another new directory, pass `--output-dir runs/my-replay`. To verify a previously generated ZIP, run `python scripts/reproduce.py --verify-archive /path/to/Knee_OA_Thesis_Results.zip`. The checked-in results remain available while the notebook runs. The default check requires exact PDF bytes. On another rendering stack, install `pypdf` and add `--allow-plot-differences` to validate numerical tables and list each nonidentical figure for visual inspection.

## Repository contents

| Path | Use |
|---|---|
| [notebooks/](notebooks/) | Canonical CPU reproduction notebook. Self-contained statistical inputs and model workflow descriptions. |
| [model_code/](model_code/) | Twelve standalone historical, replay and prospective GPU workflows. The file guide explains which ones generated study evidence. |
| [scripts/](scripts/) | Validate the release, reproduce results and extract case-level records. |
| [data/](data/) | Checksummed fields for restoring complete source records for optional model replays. |
| [results/Captions.csv](results/Captions.csv) | Index of all seven × three core tables and figures, plus six supplementary tables and four supplementary figures. |
| [results/additional_models/](results/additional_models/) | Post hoc EfficientNet and distinct 414-, 50- and five-case development comparisons. |
| [audit/](audit/) | Image and label verification, source-level replay code, per-case CNN checks, numerical precision checks and corrected secondary-test comparisons. |
| [Technical audit](docs/technical-audit.md) | Methods, verified outcomes, corrections and limits for all seven research questions. |
| [Workflow and data guide](docs/workflows.md) | Model code map, variable meanings, optional GPU inputs and reproduction boundaries. |
| [Raw-data and checkpoint replay](docs/raw-replay.md) | Verify the public PNGs and bilateral grades; replay the fitted CNNs from the original radiographs. |
| [SHA256SUMS](SHA256SUMS) | SHA-256 digests for every distributed repository file except the manifest itself. |

## Data and scope

The reference is the deposited KL label for each side in Pingjun Chen's *Knee Osteoarthritis Severity Grading Dataset*, version 1 (2018), derived from the Osteoarthritis Initiative. All 9,786 study image files matched the public source. All 8,260 retained grades matched 4,130 publisher bilateral records. Validation contained separate calibration and protocol-development groups. Clinical registry linkage and the original per-knee reader/adjudication records were unavailable. The additional 1,526 automatic-test crops had group identifiers overlapping the test split and were excluded. [Original data, DOI 10.17632/56rmx5bjcr.1](https://doi.org/10.17632/56rmx5bjcr.1) · [Dataset methods](https://doi.org/10.1016/j.compmedimag.2019.06.002)

The group bootstrap measures test-case variability for fixed fitted models. There was one training seed and no external clinical cohort. Hold-out testing, post hoc analysis and development pilots are identified separately in all results. The historical 50-case MedGemma input duplicated the beginning-of-sequence token. The corrected format was evaluated on five cases. Unavailable LoRA selection-fit memory peaks are marked as such.

## Rights

Refer to [the study rights notice](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and [the Qwen notice](Notice). The image files and foundation-model weights are obtained from their respective providers. The optional fitted parameter archive is separate from the Git source.

## Cite this release

Use the authors in CITATION.cff and version v1.0.0.

GitHub release: https://github.com/Sepidspec/knee-oa-vlm-benchmark/releases/tag/v1.0.0
