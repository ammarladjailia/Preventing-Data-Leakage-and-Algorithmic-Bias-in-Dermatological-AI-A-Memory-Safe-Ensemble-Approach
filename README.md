# Preventing Data Leakage and Algorithmic Bias in Dermatological AI: A Memory-Safe Ensemble Approach

This repository contains the official implementation of the paper **"Preventing Data Leakage and Algorithmic Bias in Dermatological AI: A Memory-Safe Ensemble Approach"**.

## Overview
Generative models like latent diffusion are increasingly deployed to synthesize minority-class images in medical datasets. However, they are prone to "generative memorization" — reproducing training examples with high fidelity. Reusing memorized artifacts introduces hidden data leakage, inflating internal metrics and posing clinical risks.

This repository provides a memory-safe, heterogeneous ensemble framework that explicitly audits synthetic images for training-data memorization prior to augmentation, and evaluates the resulting model across independent cohorts and skin phototypes.

### Key Contributions:
1. **Similarity Audit of Synthetic Images**: A hybrid semantic-structural criterion (ResNet50 cosine similarity + SSIM) with an adaptive Otsu threshold ($\tau = 0.8320$).
2. **Heterogeneous Ensemble**: A weighted soft-voting ensemble combining six diverse architectures (CNNs, Vision Transformers, and Hybrids: ResNet50, EfficientNetV2-S, ViT-Base, CoAtNet-0, ConvNeXt-S, MaxViT-Tiny).
3. **Multi-Cohort Evaluation**: Generalization testing on same-modality data (ISIC 2019) and algorithmic fairness testing across different skin tones on cross-modality data (Fitzpatrick17k).

---

## Directory Structure

```text
Ensemble_gitHub/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── data/                       # Directory for datasets (HAM10000, ISIC 2019, Fitzpatrick17k)
├── weights/                    # Directory for trained model checkpoints
├── results/                    # Directory for output metrics, CSVs, and logs
└── src/                        # Source code
    ├── 01_data_preparation.py        # Lesion-level dataset splitting
    ├── 02a_lora_finetuning.py        # Fine-tune Stable Diffusion v2.1 with LoRA
    ├── 02b_synthetic_generation.py   # Generate synthetic minority class images
    ├── 03_memorization_filtering.py  # Run the hybrid Otsu memorization filter
    ├── 04_train_ensemble.py          # Train the 6 heterogeneous models
    ├── 04_ensemble_voting.py         # Evaluate models using weighted soft-voting
    ├── 05a_evaluate_isic2019.py      # Zero-shot evaluation on ISIC 2019
    ├── 05b_evaluate_fitzpatrick17k.py# Fairness evaluation on Fitzpatrick17k
    └── 06_generate_figures.py        # Generate publication-ready figures
```

---

## Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support (Recommended: RTX 4500 Ada Generation or equivalent with 24GB+ VRAM)

### Environment Setup
Clone this repository and install the required packages:

```bash
git clone https://github.com/USERNAME/Ensemble-Memory-Safe.git
cd Ensemble-Memory-Safe
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Datasets

The pipeline requires three datasets:
1. **HAM10000** (Internal Training & Testing)
2. **ISIC 2019** (External Same-Modality Evaluation)
3. **Fitzpatrick17k** (External Fairness & Cross-Modality Evaluation)

Place the datasets in the `data/` directory.

---

## Usage Guide

To replicate the study, execute the scripts in the `src/` directory in numerical order:

### 1. Data Preparation
Split the HAM10000 dataset ensuring no lesion-level overlap:
```bash
python src/01_data_preparation.py
```

### 2. Generative Augmentation
Fine-tune Stable Diffusion with LoRA and generate minority-class candidate images:
```bash
python src/02a_lora_finetuning.py
python src/02b_synthetic_generation.py
```

### 3. Memorization Filtering
Audit the synthetic pool to remove memorized duplicates using the Hybrid ResNet50-SSIM Otsu method:
```bash
python src/03_memorization_filtering.py
```

### 4. Train and Assemble the Ensemble
Train the six individual models on the memory-safe augmented dataset, then evaluate using weighted soft-voting:
```bash
python src/04_train_ensemble.py
python src/04_ensemble_voting.py
```

### 5. External Validation & Fairness
Run evaluations on unseen, independent cohorts:
```bash
python src/05a_evaluate_isic2019.py
python src/05b_evaluate_fitzpatrick17k.py
```

### 6. Generate Figures
Reproduce the plots from the paper:
```bash
python src/06_generate_figures.py
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation
If you use this code or our filtered synthetic data, please cite our paper:
```bibtex
@article{ladjailia2026memorysafe,
  title={Preventing Data Leakage and Algorithmic Bias in Dermatological AI: A Memory-Safe Ensemble Approach},
  author={Ladjailia, Ammar and Bouzid, Aida and Zarzour, Hafed and Gulzar, Yonis and Alkanan, Mohannad and Ali, Musrrat},
  year={2026},
  journal={TBD}
}
```
