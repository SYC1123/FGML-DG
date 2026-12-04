# FGML-DG

## Motivation

A model trained on one MRI modality can struggle to segment the same anatomy in another modality because image intensity, contrast, and texture change across acquisition settings. In single-source domain generalization, the model must learn to handle those changes using labeled images from only one source domain.

FGML-DG draws on the Feynman learning technique, in which explaining a concept exposes gaps in understanding and guides further practice. The framework summarizes image appearance with feature statistics and recalls previously seen styles. It checks whether segmentation predictions stay consistent across different styles of the same image, then allocates more training to styles with higher validation errors.

![Figure 1. Motivation from the Feynman learning technique](assets/motivation.png)

## Method overview

![Figure 2. Overview of the FGML-DG framework](assets/method.png)
