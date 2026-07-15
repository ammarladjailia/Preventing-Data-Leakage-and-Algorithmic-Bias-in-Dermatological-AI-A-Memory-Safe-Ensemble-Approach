#!/usr/bin/env python3
"""
Script: External Validation on ISIC 2019 Dataset
=================================================
Evaluates the HAM10000-trained memory-safe ensemble on the ISIC 2019
dermatoscopic benchmark to provide a same-modality external validation.

KEY DESIGN DECISION: ISIC 2019 is a superset of HAM10000. To guarantee
zero data leakage, all image IDs present in the HAM10000 splits (train,
val, test) are identified and excluded before inference.

ISIC 2019 ground-truth format (one-hot CSV):
    image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC

Class mapping to HAM10000 (7 classes):
    MEL   → mel   (melanoma)
    NV    → nv    (melanocytic nevus)
    BCC   → bcc   (basal cell carcinoma)
    AK    → akiec (actinic keratosis)
    SCC   → akiec (squamous cell carcinoma ≈ intraepithelial carcinoma)
    BKL   → bkl   (benign keratosis-like lesions)
    DF    → df    (dermatofibroma)
    VASC  → vasc  (vascular lesion)

Usage:
    python 04i_external_validation_isic2019.py

Required directory layout:
    <project_root>/
    ├── data/
    │   ├── raw/                          ← HAM10000 splits (for exclusion)
    │   │   ├── train.csv
    │   │   ├── val.csv
    │   │   └── test.csv
    │   └── isic2019/
    │       ├── ISIC_2019_Training_GroundTruth.csv
    │       └── images/                   ← ISIC_XXXX.jpg files
    ├── saved_models_new/
    │   └── best_<model_name>.pth
    └── figures_for_paper_new/
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.utils import resample
from sklearn.preprocessing import label_binarize
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import logging
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

plt.style.use('seaborn-v0_8-paper')
plt.rcParams.update({'figure.dpi': 300, 'savefig.dpi': 300, 'font.size': 10})

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

_SCRIPT_ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    # Paths
    "isic2019_root":  _SCRIPT_ROOT / 'data' / 'isic2019',
    "ham_raw_root":   _SCRIPT_ROOT / 'data' / 'raw',
    "model_dir":      _SCRIPT_ROOT / 'saved_models_new',
    "fig_dir":        _SCRIPT_ROOT / 'figures_for_paper_new',
    "results_dir":    _SCRIPT_ROOT / 'results' / 'isic2019_validation',

    # Inference
    "batch_size":  64,
    "num_workers": 8,
    "image_size":  224,

    # Bootstrap confidence intervals (N=1000 is standard for medical papers)
    "n_bootstrap": 1000,
    "ci_level":    0.95,

    # Ensemble weights (identical to training configuration)
    "models": {
        "resnet50":             0.15,
        "tf_efficientnetv2_s":  0.15,
        "vit_base_patch16_224": 0.15,
        "coatnet_0_rw_224":     0.20,
        "convnext_small":       0.20,
        "maxvit_tiny_tf_224":   0.15,
    },
}

# HAM10000 canonical class order (must match training)
HAM_CLASSES   = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_TO_IDX  = {c: i for i, c in enumerate(HAM_CLASSES)}

HAM_CLASS_FULL = {
    'akiec': 'Actinic Keratosis / SCC in-situ',
    'bcc':   'Basal Cell Carcinoma',
    'bkl':   'Benign Keratosis',
    'df':    'Dermatofibroma',
    'mel':   'Melanoma',
    'nv':    'Melanocytic Nevus',
    'vasc':  'Vascular Lesion',
}

# ISIC 2019 one-hot columns → HAM10000 class
# SCC is merged into akiec (same histopathological spectrum)
ISIC2019_COL_TO_HAM = {
    'MEL':  'mel',
    'NV':   'nv',
    'BCC':  'bcc',
    'AK':   'akiec',
    'SCC':  'akiec',   # Squamous Cell Carcinoma → actinic keratosis/intraepithelial
    'BKL':  'bkl',
    'DF':   'df',
    'VASC': 'vasc',
}

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_ham10000_seen_ids() -> set:
    """Return set of ALL image IDs seen during HAM10000 training/val/test."""
    seen = set()
    for split in ('train', 'val', 'test'):
        csv_path = CONFIG["ham_raw_root"] / f'{split}.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            col = 'image_id' if 'image_id' in df.columns else df.columns[0]
            ids = df[col].astype(str).str.replace('.jpg', '', regex=False).tolist()
            seen.update(ids)
            logger.info(f"  HAM10000 {split}.csv — {len(ids)} IDs loaded")
        else:
            logger.warning(f"  HAM10000 split not found: {csv_path}")
    return seen


def load_isic2019_metadata(gt_csv: Path, img_dir: Path, seen_ids: set) -> pd.DataFrame:
    """
    Parse ISIC 2019 ground-truth CSV, map to HAM10000 classes,
    and exclude all images already seen in HAM10000.
    """
    logger.info(f"Loading ISIC 2019 ground truth: {gt_csv}")
    df = pd.read_csv(gt_csv)

    # Derive class label from one-hot columns
    oh_cols = [c for c in ISIC2019_COL_TO_HAM if c in df.columns]
    if not oh_cols:
        raise ValueError(
            "No ISIC 2019 class columns found. "
            f"Expected one of {list(ISIC2019_COL_TO_HAM.keys())} in {gt_csv}"
        )

    def decode_onehot(row):
        for col in oh_cols:
            if row[col] == 1:
                return ISIC2019_COL_TO_HAM[col]
        return None

    df['ham_class']  = df.apply(decode_onehot, axis=1)
    df['isic_col']   = df[oh_cols].idxmax(axis=1)   # original ISIC label
    df = df[df['ham_class'].notna()].copy()

    # Normalise image ID (strip extension if present)
    df['image_id'] = df['image'].astype(str).str.replace(r'\.(jpg|png|jpeg)$', '',
                                                           regex=True, flags=0)

    # --- CRITICAL: exclude HAM10000 images to prevent data leakage ---
    before = len(df)
    df = df[~df['image_id'].isin(seen_ids)].reset_index(drop=True)
    excluded = before - len(df)
    logger.info(f"  Total ISIC 2019 samples (mapped): {before}")
    logger.info(f"  Excluded (HAM10000 overlap):      {excluded}")
    logger.info(f"  Remaining for external test:      {len(df)}")

    # Keep only images that physically exist on disk
    df['img_path'] = df['image_id'].apply(
        lambda x: img_dir / f"{x}.jpg"
    )
    df = df[df['img_path'].apply(lambda p: p.exists())].reset_index(drop=True)
    logger.info(f"  Images found on disk:             {len(df)}")

    # Class index
    df['class_idx'] = df['ham_class'].map(CLASS_TO_IDX)

    # Log class distribution
    logger.info("\n  Class distribution (after exclusion):")
    for cls in HAM_CLASSES:
        n = (df['ham_class'] == cls).sum()
        logger.info(f"    {cls:6s}: {n:5d}")

    return df


class ISIC2019Dataset(Dataset):
    """PyTorch Dataset wrapping the filtered ISIC 2019 metadata."""

    def __init__(self, metadata: pd.DataFrame, transform=None):
        self.data      = metadata.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row   = self.data.iloc[idx]
        image = Image.open(row['img_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return {
            'image':       image,
            'label':       int(row['class_idx']),
            'ham_class':   row['ham_class'],
            'isic_label':  row['isic_col'],
            'image_id':    row['image_id'],
        }


def get_inference_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_ensemble() -> dict:
    """Load all six trained models from saved checkpoints."""
    logger.info("\n" + "=" * 70)
    logger.info("LOADING ENSEMBLE MODELS")
    logger.info("=" * 70)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaded = {}

    for name in CONFIG["models"]:
        ckpt = CONFIG["model_dir"] / f"best_{name}.pth"
        try:
            model = timm.create_model(name, pretrained=False,
                                      num_classes=len(HAM_CLASSES))
            state = torch.load(ckpt, map_location=device)
            # Handle wrapped checkpoints
            if isinstance(state, dict):
                for key in ('model_state_dict', 'state_dict'):
                    if key in state:
                        state = state[key]
                        break
            model.load_state_dict(state)
            model.eval()
            loaded[name] = model.to(device)
            logger.info(f"  ✅  {name}")
        except Exception as exc:
            logger.error(f"  ❌  {name}: {exc}")

    logger.info(f"\n  {len(loaded)}/{len(CONFIG['models'])} models loaded\n")
    return loaded


# ============================================================================
# INFERENCE
# ============================================================================

@torch.no_grad()
def run_inference(models: dict, dataloader: DataLoader) -> pd.DataFrame:
    """Weighted soft-voting ensemble inference over the full ISIC 2019 subset."""
    device = next(iter(models.values())).parameters().__next__().device

    total_weight = sum(CONFIG["models"][n] for n in models)

    records = []
    for batch in tqdm(dataloader, desc="Inference (ISIC 2019)"):
        images    = batch['image'].to(device)
        labels    = batch['label'].numpy()
        ham_cls   = batch['ham_class']
        isic_lbl  = batch['isic_label']
        image_ids = batch['image_id']

        weighted_probs = torch.zeros(images.size(0), len(HAM_CLASSES),
                                     device=device)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            for name, model in models.items():
                w = CONFIG["models"][name]
                logits = model(images)
                weighted_probs += w * torch.softmax(logits, dim=1)

        weighted_probs = (weighted_probs / total_weight).cpu().numpy()
        preds = weighted_probs.argmax(axis=1)

        for i in range(len(preds)):
            rec = {
                'image_id':      image_ids[i],
                'true_label':    int(labels[i]),
                'pred_label':    int(preds[i]),
                'true_class':    ham_cls[i],
                'pred_class':    HAM_CLASSES[preds[i]],
                'isic_original': isic_lbl[i],
                'correct':       int(preds[i] == labels[i]),
                'confidence':    float(weighted_probs[i].max()),
            }
            for j, cls in enumerate(HAM_CLASSES):
                rec[f'prob_{cls}'] = float(weighted_probs[i, j])
            records.append(rec)

    return pd.DataFrame(records)


# ============================================================================
# METRICS
# ============================================================================

def bootstrap_ci(y_true, y_pred, metric_fn, n_iter=1000, ci=0.95):
    """Non-parametric bootstrap 95% confidence interval for a scalar metric."""
    scores = []
    rng    = np.random.default_rng(42)
    n      = len(y_true)
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        try:
            scores.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            pass
    lo = np.percentile(scores, 100 * (1 - ci) / 2)
    hi = np.percentile(scores, 100 * (1 - (1 - ci) / 2))
    return lo, hi


def compute_all_metrics(results: pd.DataFrame) -> dict:
    """Compute full classification metrics with bootstrap CIs."""
    y_true = results['true_label'].values
    y_pred = results['pred_label'].values

    acc  = accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    rec  = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f1   = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100

    # Weighted averages
    prec_w = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100
    rec_w  = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100
    f1_w   = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100

    # Bootstrap CIs (accuracy)
    acc_lo, acc_hi = bootstrap_ci(
        y_true, y_pred,
        lambda yt, yp: accuracy_score(yt, yp) * 100,
        n_iter=CONFIG["n_bootstrap"],
    )

    # AUC (macro one-vs-rest)
    y_prob = results[[f'prob_{c}' for c in HAM_CLASSES]].values
    y_bin  = label_binarize(y_true, classes=list(range(len(HAM_CLASSES))))
    try:
        auc = roc_auc_score(y_bin, y_prob, average='macro',
                            multi_class='ovr') * 100
    except Exception:
        auc = float('nan')

    # Per-class
    per_class = {}
    for idx, cls in enumerate(HAM_CLASSES):
        mask = y_true == idx
        if mask.sum() == 0:
            continue
        per_class[cls] = {
            'precision': precision_score(y_true == idx, y_pred == idx,
                                         zero_division=0) * 100,
            'recall':    recall_score(y_true == idx, y_pred == idx,
                                      zero_division=0) * 100,
            'f1':        f1_score(y_true == idx, y_pred == idx,
                                  zero_division=0) * 100,
            'support':   int(mask.sum()),
        }

    return {
        'n':            len(results),
        'accuracy':     acc,
        'acc_ci':       (acc_lo, acc_hi),
        'precision_m':  prec,
        'recall_m':     rec,
        'f1_m':         f1,
        'precision_w':  prec_w,
        'recall_w':     rec_w,
        'f1_w':         f1_w,
        'auc':          auc,
        'per_class':    per_class,
    }


def compute_isic_source_breakdown(results: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per original ISIC 2019 class (before merging SCC→akiec)."""
    rows = []
    for isic_lbl in sorted(results['isic_original'].unique()):
        sub  = results[results['isic_original'] == isic_lbl]
        acc  = accuracy_score(sub['true_label'], sub['pred_label']) * 100
        mapped = ISIC2019_COL_TO_HAM.get(isic_lbl, '?')
        rows.append({
            'ISIC_Class': isic_lbl,
            'Maps_to':    mapped,
            'N':          len(sub),
            'Accuracy':   round(acc, 2),
        })
    return pd.DataFrame(rows).sort_values('ISIC_Class')


# ============================================================================
# VISUALIZATIONS
# ============================================================================

COLORS_7 = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0',
            '#F44336', '#00BCD4', '#FF5722']


def plot_confusion_matrix(results: pd.DataFrame, out_dir: Path):
    y_true = results['true_label'].values
    y_pred = results['pred_label'].values

    cm      = confusion_matrix(y_true, y_pred, labels=list(range(len(HAM_CLASSES))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_norm = np.nan_to_num(cm_norm)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=HAM_CLASSES, yticklabels=HAM_CLASSES,
                ax=axes[0], cbar=False)
    axes[0].set_title('Confusion Matrix (counts)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Predicted', fontsize=11)
    axes[0].set_ylabel('True', fontsize=11)

    # Normalised
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', vmin=0, vmax=1,
                xticklabels=HAM_CLASSES, yticklabels=HAM_CLASSES,
                ax=axes[1], cbar=True)
    axes[1].set_title('Confusion Matrix (normalised per row)', fontsize=13,
                      fontweight='bold')
    axes[1].set_xlabel('Predicted', fontsize=11)
    axes[1].set_ylabel('True', fontsize=11)

    plt.suptitle('External Validation — ISIC 2019 Confusion Matrices',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(out_dir / f'isic2019_confusion_matrix{ext}',
                    bbox_inches='tight')
    plt.close()
    logger.info("  Saved: isic2019_confusion_matrix.png/.pdf")


def plot_per_class_performance(metrics: dict, out_dir: Path):
    classes   = list(metrics['per_class'].keys())
    precisions = [metrics['per_class'][c]['precision'] for c in classes]
    recalls    = [metrics['per_class'][c]['recall']    for c in classes]
    f1s        = [metrics['per_class'][c]['f1']        for c in classes]
    supports   = [metrics['per_class'][c]['support']   for c in classes]

    x  = np.arange(len(classes))
    w  = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w,  precisions, w, label='Precision', color='#2196F3',
           edgecolor='black', linewidth=0.8)
    ax.bar(x,      recalls,    w, label='Recall',    color='#4CAF50',
           edgecolor='black', linewidth=0.8)
    ax.bar(x + w,  f1s,        w, label='F1-Score',  color='#FF9800',
           edgecolor='black', linewidth=0.8)

    # Sample size annotations
    for i, (xi, s) in enumerate(zip(x, supports)):
        ax.text(xi, -7, f'n={s}', ha='center', va='top', fontsize=8,
                color='#555')

    ax.set_xticks(x)
    ax.set_xticklabels([HAM_CLASS_FULL[c] for c in classes],
                       rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_ylim(0, 110)
    ax.set_title('Per-Class Performance on ISIC 2019 External Validation',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(out_dir / f'isic2019_per_class{ext}', bbox_inches='tight')
    plt.close()
    logger.info("  Saved: isic2019_per_class.png/.pdf")


def plot_internal_vs_external(metrics: dict, out_dir: Path):
    """Side-by-side comparison: internal (HAM10000) vs external (ISIC 2019)."""
    # Internal results from the paper (Table 3 in article)
    internal = {
        'akiec': {'precision': 85.71, 'recall': 85.71, 'f1': 85.71},
        'bcc':   {'precision': 86.59, 'recall': 92.21, 'f1': 89.31},
        'bkl':   {'precision': 83.70, 'recall': 93.33, 'f1': 88.25},
        'df':    {'precision': 84.21, 'recall': 94.12, 'f1': 88.89},
        'mel':   {'precision': 78.92, 'recall': 78.44, 'f1': 78.68},
        'nv':    {'precision': 97.55, 'recall': 94.83, 'f1': 96.17},
        'vasc':  {'precision': 87.50, 'recall': 100.00,'f1': 93.33},
    }

    classes = HAM_CLASSES
    x  = np.arange(len(classes))
    w  = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for ax_idx, metric_key in enumerate(('precision', 'recall', 'f1')):
        int_vals = [internal[c][metric_key] for c in classes]
        ext_vals = [metrics['per_class'].get(c, {}).get(
                        {'precision': 'precision', 'recall': 'recall',
                         'f1': 'f1'}[metric_key], 0) for c in classes]

        axes[ax_idx].bar(x - w/2, int_vals, w,
                         label='Internal (HAM10000)', color='#2196F3',
                         edgecolor='black', linewidth=0.8, alpha=0.85)
        axes[ax_idx].bar(x + w/2, ext_vals, w,
                         label='External (ISIC 2019)', color='#FF5722',
                         edgecolor='black', linewidth=0.8, alpha=0.85)

        axes[ax_idx].set_xticks(x)
        axes[ax_idx].set_xticklabels(classes, rotation=30, ha='right',
                                     fontsize=9)
        axes[ax_idx].set_ylim(0, 110)
        axes[ax_idx].set_title(
            f"{'Precision' if metric_key=='precision' else 'Recall' if metric_key=='recall' else 'F1-Score'} (%)",
            fontsize=12, fontweight='bold'
        )
        axes[ax_idx].grid(axis='y', alpha=0.3)
        if ax_idx == 0:
            axes[ax_idx].set_ylabel('Score (%)', fontsize=12)
        axes[ax_idx].legend(fontsize=9)

    plt.suptitle('Internal vs. External Performance per Class\n'
                 '(HAM10000 validation  ←→  ISIC 2019 external test)',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(out_dir / f'isic2019_internal_vs_external{ext}',
                    bbox_inches='tight')
    plt.close()
    logger.info("  Saved: isic2019_internal_vs_external.png/.pdf")


def plot_isic_source_accuracy(source_df: pd.DataFrame, out_dir: Path):
    """Bar chart of accuracy per original ISIC 2019 label (before merging)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [COLORS_7[i % len(COLORS_7)] for i in range(len(source_df))]
    bars = ax.bar(source_df['ISIC_Class'], source_df['Accuracy'],
                  color=colors, edgecolor='black', linewidth=0.8)

    for bar, (_, row) in zip(bars, source_df.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{row['Accuracy']:.1f}%\n(n={row['N']})",
                ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Original ISIC 2019 Class', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_title('Accuracy per Original ISIC 2019 Class\n'
                 '(SCC mapped to akiec for inference)', fontsize=12,
                 fontweight='bold')
    ax.axhline(y=source_df['Accuracy'].mean(), color='red',
               linestyle='--', linewidth=2, label='Mean accuracy')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(out_dir / f'isic2019_by_source_class{ext}',
                    bbox_inches='tight')
    plt.close()
    logger.info("  Saved: isic2019_by_source_class.png/.pdf")


def plot_confidence_distribution(results: pd.DataFrame, out_dir: Path):
    """Histogram of prediction confidence split by correct / incorrect."""
    fig, ax = plt.subplots(figsize=(9, 5))
    correct   = results[results['correct'] == 1]['confidence']
    incorrect = results[results['correct'] == 0]['confidence']

    ax.hist(correct,   bins=40, alpha=0.65, color='#4CAF50',
            label=f'Correct (n={len(correct)})',   density=True)
    ax.hist(incorrect, bins=40, alpha=0.65, color='#F44336',
            label=f'Incorrect (n={len(incorrect)})', density=True)

    ax.set_xlabel('Ensemble Confidence (max softmax probability)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Prediction Confidence Distribution — ISIC 2019',
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        fig.savefig(out_dir / f'isic2019_confidence{ext}', bbox_inches='tight')
    plt.close()
    logger.info("  Saved: isic2019_confidence.png/.pdf")


# ============================================================================
# LATEX TABLE GENERATION
# ============================================================================

def generate_latex_tables(metrics: dict, source_df: pd.DataFrame,
                           out_dir: Path):
    """Generate publication-ready LaTeX tables."""

    # --- Table 1: Overall + per-class summary ---
    acc    = metrics['accuracy']
    ci_lo  = metrics['acc_ci'][0]
    ci_hi  = metrics['acc_ci'][1]
    auc    = metrics['auc']
    rec_m  = metrics['recall_m']
    prec_m = metrics['precision_m']
    f1_m   = metrics['f1_m']

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{External Validation on ISIC 2019: Overall and Per-Class Performance}",
        r"\label{tab:isic2019_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Diagnostic Class} & \textbf{Precision (\%)} & "
        r"\textbf{Recall (\%)} & \textbf{F1-Score (\%)} & "
        r"\textbf{Support ($n$)} \\",
        r"\midrule",
    ]

    for cls in HAM_CLASSES:
        if cls not in metrics['per_class']:
            continue
        d = metrics['per_class'][cls]
        lines.append(
            f"{HAM_CLASS_FULL[cls]:40s} & {d['precision']:.2f} & "
            f"{d['recall']:.2f} & {d['f1']:.2f} & {d['support']} \\\\"
        )

    lines += [
        r"\midrule",
        rf"\textbf{{Global Accuracy}} & \multicolumn{{3}}{{c}}{{"
        rf"\textbf{{{acc:.2f}\% (95\% CI: [{ci_lo:.2f}, {ci_hi:.2f}])}}}}"
        rf" & \textbf{{{metrics['n']}}} \\",
        rf"\textbf{{Macro Average}} & {prec_m:.2f} & {rec_m:.2f} & "
        rf"{f1_m:.2f} & {metrics['n']} \\",
        rf"\textbf{{AUC (macro OvR)}} & \multicolumn{{4}}{{c}}{{"
        rf"\textbf{{{auc:.2f}\%}}}} \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]

    with open(out_dir / 'table_isic2019_results.tex', 'w') as f:
        f.write('\n'.join(lines))
    logger.info("  Saved: table_isic2019_results.tex")

    # --- Table 2: ISIC 2019 source class breakdown ---
    lines2 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{External Validation: Accuracy by Original ISIC 2019 Class "
        r"(SCC merged into \texttt{akiec})}",
        r"\label{tab:isic2019_source}",
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        r"\textbf{ISIC 2019 Class} & \textbf{Mapped to} & "
        r"\textbf{$n$} & \textbf{Accuracy (\%)} \\",
        r"\midrule",
    ]
    for _, row in source_df.iterrows():
        lines2.append(
            f"\\texttt{{{row['ISIC_Class']}}} & "
            f"\\texttt{{{row['Maps_to']}}} & "
            f"{int(row['N'])} & {row['Accuracy']:.2f} \\\\"
        )
    lines2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    with open(out_dir / 'table_isic2019_source.tex', 'w') as f:
        f.write('\n'.join(lines2))
    logger.info("  Saved: table_isic2019_source.tex")

    # --- Table 3: Internal vs External (for paper) ---
    internal_acc   = 92.48
    internal_rec_m = 91.24
    internal_f1_m  = 88.62

    lines3 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Internal vs.\ External Validation: Ensemble Performance Summary}",
        r"\label{tab:internal_vs_external}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Evaluation Set} & \textbf{$N$} & \textbf{Accuracy (\%)} & "
        r"\textbf{Macro-Recall (\%)} & \textbf{Macro-F1 (\%)} \\",
        r"\midrule",
        rf"Internal (HAM10000 val.) & 1502 & {internal_acc:.2f} & "
        rf"{internal_rec_m:.2f} & {internal_f1_m:.2f} \\",
        rf"External (ISIC 2019)     & {metrics['n']} & {acc:.2f} & "
        rf"{rec_m:.2f} & {f1_m:.2f} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    with open(out_dir / 'table_internal_vs_external.tex', 'w') as f:
        f.write('\n'.join(lines3))
    logger.info("  Saved: table_internal_vs_external.tex")


# ============================================================================
# MAIN
# ============================================================================

def main():
    logger.info("=" * 70)
    logger.info("EXTERNAL VALIDATION — ISIC 2019")
    logger.info("Memory-safe heterogeneous ensemble | Zero-shot inference")
    logger.info("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device : {device}")
    if device.type == 'cuda':
        logger.info(f"GPU    : {torch.cuda.get_device_name(0)}")

    # Create output directories
    out_dir = CONFIG["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    CONFIG["fig_dir"].mkdir(parents=True, exist_ok=True)

    # ---- Step 1: identify HAM10000 images to exclude ----
    logger.info("\n[1/6] Identifying HAM10000 images to exclude...")
    seen_ids = load_ham10000_seen_ids()
    logger.info(f"  Total HAM10000 IDs to exclude: {len(seen_ids)}")

    # ---- Step 2: load ISIC 2019 metadata ----
    logger.info("\n[2/6] Loading ISIC 2019 metadata...")
    gt_csv  = CONFIG["isic2019_root"] / 'ISIC_2019_Training_GroundTruth.csv'
    img_dir = CONFIG["isic2019_root"] / 'images'

    if not gt_csv.exists():
        logger.error(f"Ground truth CSV not found: {gt_csv}")
        logger.info("\nTo download ISIC 2019:")
        logger.info("  https://challenge.isic-archive.com/data/#2019")
        logger.info("  Place ISIC_2019_Training_GroundTruth.csv and images/ in:")
        logger.info(f"  {CONFIG['isic2019_root']}/")
        return

    metadata = load_isic2019_metadata(gt_csv, img_dir, seen_ids)

    if len(metadata) == 0:
        logger.error("No usable images found. Check paths and CSV format.")
        return

    # ---- Step 3: build DataLoader ----
    logger.info("\n[3/6] Building DataLoader...")
    dataset    = ISIC2019Dataset(metadata, transform=get_inference_transform())
    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=(device.type == 'cuda'),
    )
    logger.info(f"  Samples : {len(dataset)}")
    logger.info(f"  Batches : {len(dataloader)}")

    # ---- Step 4: load ensemble ----
    logger.info("\n[4/6] Loading ensemble models...")
    models = load_ensemble()
    if not models:
        logger.error("No models loaded. Check saved_models_new/ directory.")
        return

    # ---- Step 5: inference ----
    logger.info("\n[5/6] Running inference...")
    results = run_inference(models, dataloader)

    raw_csv = out_dir / 'isic2019_predictions.csv'
    results.to_csv(raw_csv, index=False)
    logger.info(f"  Raw predictions saved: {raw_csv}")

    # ---- Step 6: metrics & visualizations ----
    logger.info("\n[6/6] Computing metrics and generating figures...")

    metrics    = compute_all_metrics(results)
    source_df  = compute_isic_source_breakdown(results)

    # Save metrics JSON
    metrics_out = {k: v for k, v in metrics.items() if k != 'acc_ci'}
    metrics_out['acc_ci_lo'] = metrics['acc_ci'][0]
    metrics_out['acc_ci_hi'] = metrics['acc_ci'][1]
    with open(out_dir / 'isic2019_metrics.json', 'w') as f:
        json.dump(metrics_out, f, indent=2)

    source_df.to_csv(out_dir / 'isic2019_source_breakdown.csv', index=False)

    # Figures
    plot_confusion_matrix(results, out_dir)
    plot_per_class_performance(metrics, out_dir)
    plot_internal_vs_external(metrics, out_dir)
    plot_isic_source_accuracy(source_df, out_dir)
    plot_confidence_distribution(results, out_dir)

    # LaTeX tables
    generate_latex_tables(metrics, source_df, out_dir)

    # ---- Print summary ----
    logger.info("\n" + "=" * 70)
    logger.info("EXTERNAL VALIDATION SUMMARY — ISIC 2019")
    logger.info("=" * 70)
    logger.info(f"  Samples evaluated : {metrics['n']}")
    logger.info(f"  Accuracy          : {metrics['accuracy']:.2f}%  "
                f"(95% CI: [{metrics['acc_ci'][0]:.2f}, "
                f"{metrics['acc_ci'][1]:.2f}])")
    logger.info(f"  Macro Precision   : {metrics['precision_m']:.2f}%")
    logger.info(f"  Macro Recall      : {metrics['recall_m']:.2f}%")
    logger.info(f"  Macro F1-Score    : {metrics['f1_m']:.2f}%")
    logger.info(f"  AUC (macro OvR)   : {metrics['auc']:.2f}%")
    logger.info("-" * 70)
    logger.info(f"  {'Class':<8} {'Precision':>10} {'Recall':>10} "
                f"{'F1':>10} {'N':>8}")
    logger.info(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*8}")
    for cls in HAM_CLASSES:
        if cls not in metrics['per_class']:
            continue
        d = metrics['per_class'][cls]
        logger.info(f"  {cls:<8} {d['precision']:>9.2f}% "
                    f"{d['recall']:>9.2f}% {d['f1']:>9.2f}% "
                    f"{d['support']:>8}")
    logger.info("=" * 70)
    logger.info(f"\nAll outputs saved in: {out_dir}/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
