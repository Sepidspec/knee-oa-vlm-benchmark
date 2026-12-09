# Data, models and software acknowledgments

## Source images and grading reference

Pingjun Chen released the *Knee Osteoarthritis Severity Grading Dataset*, version 1 (4 September 2018), through Mendeley Data under CC BY 4.0. It is derived from the Osteoarthritis Initiative. Shashwat Tiwari redistributed the cropped images on Kaggle. The reference for the benchmark is the deposited side-specific Kellgren–Lawrence grade. The package includes derived evaluations, source identifiers, labels and checksums for reproducibility. Obtain the radiographs from the source. [Mendeley Data](https://doi.org/10.17632/56rmx5bjcr.1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [dataset methods](https://doi.org/10.1016/j.compmedimag.2019.06.002) · [Kaggle redistribution](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)

## Model providers

**Built with Qwen.** The Qwen LoRA adapter was fitted on the stated downstream training subset.

- **Qwen2.5-VL-3B-Instruct.** The frozen revision for the primary experiment is `66285546d2b821cf421d4f5eb2576359d3770cd3`. Reproducing model inference or LoRA training requires the original base model, subject to Alibaba Cloud's Qwen Research License. The top-level Notice gives the provider's attribution. The original license text is included in `notices/Qwen_model_LICENSE.txt`. [Frozen model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)
- **ResNet-18 and EfficientNetV2-S.** The training workflows use torchvision implementations. Model weights and training datasets are subject to their respective terms. [ResNet-18 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) · [EfficientNetV2-S documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html)
- **InternVL3.5-4B-HF.** The development pilot uses OpenGVLab's checkpoint. [Exact model card and terms](https://huggingface.co/OpenGVLab/InternVL3_5-4B-HF)
- **MedGemma 1.5 4B.** The development pilot uses Google's instruction-tuned checkpoint. Access and use are subject to the provider's terms. [Exact model card and terms](https://huggingface.co/google/medgemma-1.5-4b-it)

## Software

The workflows use third-party libraries including PyTorch, torchvision, transformers, PEFT, accelerate, bitsandbytes, NumPy, pandas, SciPy, scikit-learn, Matplotlib, Pillow and h5py. Their upstream licenses apply to the corresponding components. The project rights notice covers original study materials.
