# Verify images and fitted models

Run the commands below from the root of the source repository with normal Python assertions enabled. Use a new directory under `runs/` for regenerated outputs. The ordinary statistical notebook needs neither the image archive nor model weights. These optional checks re-read the images or compute fresh predictions from the fitted parameters.

## Source image and label audit

Download the upstream `KneeXrayData.zip` from Pingjun Chen's *Knee Osteoarthritis Severity Grading Dataset*, Mendeley Data, version 1 (2018). For the image-only check, the script can also verify the Kaggle redistribution or a directory containing `train/`, `val/`, `test/` and `auto_test/`. [Original deposit](https://doi.org/10.17632/56rmx5bjcr.1) · [Kaggle redistribution](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)

```bash
python audit/source_data/verify_public_archive.py /path/to/KneeXrayData.zip
```

The script uses NumPy, pandas and Pillow. Checking the deposited bilateral HDF5 records also requires h5py and the Mendeley ZIP. All 9,786 public crops are checked against the manifest. The Mendeley ZIP check also verifies both retained side-specific grades from each of 4,130 publisher records. The manifest contains the published image filenames, reference grades, source identifiers and derived image hashes. A publisher record pairs the two sides from the same bilateral source; its relation to a clinical registry was not independently verified.

## Checkpoints used in the audit

The optional fitted-checkpoint ZIP keeps the original parameter-file bytes. It contains two ResNet state dictionaries, one EfficientNet state dictionary and the Qwen LoRA adapter with its matching PEFT configuration. Use the original weight hashes below to identify an existing local copy. The optional replay scripts check the checkpoint and image hashes before evaluating. Original radiographs and upstream base models are retrieved from their providers.

| Model | Checkpoint file inside the companion ZIP | SHA-256 |
|---|---|---|
| Full ResNet-18 | `checkpoints/cnn_full.pt` | `7b0468bc5e87a1b16f8da79b77e456d8f8356adf65592154fd32b6e8f17967da` |
| Subset ResNet-18 | `checkpoints/cnn_20.pt` | `02584b815df67283506e2584d77cafeae9be7867cd6b9758b689ce7069f2bd69` |
| EfficientNetV2-S | `checkpoints/efficientnet/full_refit_best.pt` | `a87c0eef1a55dfc8f60e8cdeb4f048cbb4490ed6fa4d07e2cd4d1f717e373b87` |
| Qwen LoRA | `checkpoints/lora_20/adapter_model.safetensors` | `591179497a7222de84175c4bea7e3cc37330a354344daffe88e663771f43889f` |

## Both ResNet checkpoints on CPU

Supply the Kaggle PNG ZIP and leave the fitted-checkpoint ZIP intact. The extraction helper writes the archived analysis records into a new directory. Its `--full-manifest` option supplies the public image paths and SHA-256 values used by the pixel replay.

```bash
python scripts/extract_study_records.py runs/resnet-inputs --full-manifest
python audit/resnet/replay_resnet_from_images.py \
  --images /path/to/kaggle-images.zip \
  --weights /path/to/fitted-checkpoints.zip \
  --study runs/resnet-inputs \
  --out runs/resnet-cpu
```

The original replay matched grades for all 3,312 test predictions across the two fitted ResNets and all 5,664 test, calibration, development and available robustness predictions combined. The reference summary is `audit/resnet/ResNet_image_replay.csv`. Running the separate check on the images requires CPU PyTorch and torchvision as well as NumPy, pandas and Pillow. Both the ResNet and EfficientNet archived CPU replays used Python 3.12.16, PyTorch 2.11.0+cpu, torchvision 0.26.0+cpu and Pillow 13.0.0.

## Post hoc EfficientNet checkpoint on CPU

Extract the fitted EfficientNet file and pass the supplied compact reference archives and full manifest. The reference archives contain derived records only. Use `--precision fp16` on supported hardware to run a second, separate comparison and change the output directory so that its files are retained.

```bash
python audit/efficientnet/replay_efficientnet.py \
  --images /path/to/kaggle-images.zip \
  --weights /path/to/checkpoints/efficientnet/full_refit_best.pt \
  --manifest audit/source_data/working_image_manifest.csv \
  --test-archive audit/efficientnet/test_reference_records.zip \
  --development-archive audit/efficientnet/development_reference_records.zip \
  --precision fp32 --out runs/efficientnet-fp32
```

The original CUDA FP16 test QWK was 0.8144. CPU FP32 matched 1,637/1,656 original test grades (QWK 0.8142). CPU FP16 matched 1,655/1,656 (QWK 0.8143). The original device used CUDA FP16 autocast on FP32 parameters. CPU FP16 is a cross-device precision check. The [CUDA replay notebook](../model_code/EfficientNet_Original_CUDA_Replay.ipynb) contains the separate GPU procedure. The [precision comparison](../audit/efficientnet/EfficientNet_precision_comparison.csv) gives agreement and paired uncertainty by precision.

## Qwen adaptation and pretrained development pilots

The Qwen adapter was trained using the 578-group label subset. Use `checkpoints/lora_20/` with the separately available Qwen2.5-VL-3B-Instruct base at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. The accompanying `adapter_config.json` identifies the same base. Follow the historical four-bit model and prompt settings in the model notebooks to compare scores to the study. The CPU statistical and image audits did not repeat full-cohort quantized GPU scoring. InternVL and MedGemma were development pilots using their upstream pretrained models. The 50-case MedGemma results belong to the legacy input procedure; the native input pipeline was checked on five cases. [Qwen model revision](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)
