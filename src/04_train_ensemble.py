#!/usr/bin/env python3
"""
================================================================================
SCRIPT 04d: ADVANCED ENSEMBLE TRAINING WITH MEMORIZATION VERIFICATION
================================================================================
Train 6 models (ResNet50 + EfficientNetV2 + ViT + CoAtNet + ConvNeXt + MaxViT)
Verify no memorized synthetic data is used (Critical for publication)
Use advanced techniques: Mixup, Label Smoothing, TTA, Weighted Ensemble
Target: 95-97% accuracy for Medical Image Analysis (IF 10.9)

Author: Research Team
Date: January 2026
Institution: University
================================================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import timm
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import logging
import json
from datetime import datetime
from tqdm import tqdm
from collections import Counter
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================================================================
# CONFIGURATION & SETUP
# ============================================================================

# INDIVIDUAL MODEL HYPERPARAMETERS (optimized based on experiments)
MODEL_SPECIFIC_CONFIG = {
    # ResNet50: Use V3's proven parameters (achieved 89.61% in V3)
    "resnet50": {
        "learning_rate": 1e-4,         # Higher LR works best
        "use_mixup": False,            # No Mixup for CNNs
        "label_smoothing": 0.0,        # No label smoothing (V3 style)
        "use_gradient_clip": False,
        "scheduler_patience": 4,
        "weight": 0.15,
    },
    # EfficientNetV2: Needs lower LR than ResNet
    "tf_efficientnetv2_s": {
        "learning_rate": 5e-5,         # Lower than ResNet (was 1e-4, too high)
        "use_mixup": False,            # No Mixup
        "label_smoothing": 0.05,       # Slight smoothing
        "use_gradient_clip": True,     # EfficientNet benefits from clipping
        "scheduler_patience": 5,
        "weight": 0.12,                # Lower weight (87.02% underperformed)
    },
    # ViT: Transformer needs low LR + regularization (achieved 90.55%)
    "vit_base_patch16_224": {
        "learning_rate": 2e-5,         # Very low for ViT
        "use_mixup": True,             # Mixup helps
        "label_smoothing": 0.1,        # More regularization
        "use_gradient_clip": True,
        "scheduler_patience": 6,
        "weight": 0.18,                # Good performance
    },
    # CoAtNet: Best performer (91.61%), keep current settings
    "coatnet_0_rw_224": {
        "learning_rate": 3e-5,         # Optimal for CoAtNet
        "use_mixup": True,
        "label_smoothing": 0.1,
        "use_gradient_clip": True,
        "scheduler_patience": 5,
        "weight": 0.25,                # Highest weight (best performer)
    },
    # ConvNeXt: Hybrid CNN design
    "convnext_small": {
        "learning_rate": 5e-5,
        "use_mixup": True,
        "label_smoothing": 0.1,
        "use_gradient_clip": True,
        "scheduler_patience": 5,
        "weight": 0.18,
    },
    # MaxViT: Multi-axis attention
    "maxvit_tiny_tf_224": {
        "learning_rate": 3e-5,
        "use_mixup": True,
        "label_smoothing": 0.1,
        "use_gradient_clip": True,
        "scheduler_patience": 5,
        "weight": 0.12,
    },
}

# Global hyperparameters
CONFIG = {
    # Models Configuration (weights from MODEL_SPECIFIC_CONFIG)
    "models": {
        "resnet50": {"type": "cnn"},
        "tf_efficientnetv2_s": {"type": "cnn"},
        "vit_base_patch16_224": {"type": "transformer"},
        "coatnet_0_rw_224": {"type": "hybrid"},
        "convnext_small": {"type": "hybrid"},
        "maxvit_tiny_tf_224": {"type": "hybrid"},
    },
    
    # Training Parameters
    "num_classes": 7,
    "image_size": 224,
    "batch_size": 32,
    "num_epochs": 40,              # Increased from 35
    "weight_decay": 1e-4,
    "patience": 10,                # Increased patience
    
    # Advanced Techniques
    "use_tta": True,
    "mixup_alpha": 0.2,
    
    # Ensemble
    "ensemble_method": "weighted_soft_voting",
    
    # Data
    "num_workers": 4,
    "pin_memory": True,
    "use_class_weights": True,
    
    # Critical: Memorization verification
    "verify_memorization": True,
}

# Class definitions
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}
CLASS_NAMES_FULL = {
    'akiec': 'Actinic keratosis',
    'bcc': 'Basal cell carcinoma',
    'bkl': 'Benign keratosis',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic nevus',
    'vasc': 'Vascular lesion'
}


# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging():
    """Configure logging with forced flushing."""
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f"04d_ensemble_verified_{timestamp}.log"
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)
    logger.handlers = []
    
    # File handler
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger, log_file


logger, LOG_FILE = setup_logging()


def log_and_flush(message: str, level: str = "info"):
    """Log message and force flush."""
    if level == "info":
        logger.info(message)
    elif level == "error":
        logger.error(message)
    elif level == "warning":
        logger.warning(message)
    elif level == "debug":
        logger.debug(message)
    
    for handler in logger.handlers:
        handler.flush()


# ============================================================================
# CRITICAL: MEMORIZATION VERIFICATION
# ============================================================================

def verify_no_memorization(augmented_dir: Path) -> dict:
    """
    CRITICAL FUNCTION: Verify that only filtered synthetic images are used.
    This ensures no memorized images contaminate the training set.
    
    Args:
        augmented_dir: Path to augmented data directory
        
    Returns:
        dict: Verification statistics
        
    Raises:
        ValueError: If verification fails
    """
    log_and_flush("\n" + "="*80)
    log_and_flush("🔍 CRITICAL: MEMORIZATION VERIFICATION")
    log_and_flush("="*80)
    
    # Load augmented training data
    train_csv = augmented_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv}")
    
    train_df = pd.read_csv(train_csv)
    log_and_flush(f"✅ Loaded training data: {train_csv}")
    
    # Separate real vs synthetic
    synthetic_df = train_df[train_df['image_id'].str.startswith('synthetic_')]
    real_df = train_df[~train_df['image_id'].str.startswith('synthetic_')]
    
    log_and_flush(f"\n📊 Dataset composition:")
    log_and_flush(f"   Real images      : {len(real_df):,}")
    log_and_flush(f"   Synthetic images : {len(synthetic_df):,}")
    log_and_flush(f"   Total            : {len(train_df):,}")
    
    # Verify filtered directory exists
    filtered_dir = Path("data/synthetic/filtered_no_leakage")
    if not filtered_dir.exists():
        raise FileNotFoundError(f"Filtered directory not found: {filtered_dir}")
    
    filtered_images = set(p.stem for p in filtered_dir.glob("*.jpg"))
    log_and_flush(f"\n✅ Filtered synthetic images available: {len(filtered_images):,}")
    
    # Check each synthetic image
    synthetic_ids = set(synthetic_df['image_id'].values)
    verified_count = 0
    missing_list = []
    
    for syn_id in synthetic_ids:
        if syn_id in filtered_images:
            verified_count += 1
        else:
            missing_list.append(syn_id)
    
    verification_rate = (verified_count / len(synthetic_ids) * 100) if len(synthetic_ids) > 0 else 0
    
    log_and_flush(f"\n🔍 Verification results:")
    log_and_flush(f"   ✅ Verified (in filtered_no_leakage): {verified_count:,}/{len(synthetic_ids):,} ({verification_rate:.1f}%)")
    log_and_flush(f"   ❌ Missing (not in filtered):         {len(missing_list):,}")
    
    if missing_list:
        log_and_flush(f"\n⚠️ Missing images (first 10):")
        for syn_id in missing_list[:10]:
            log_and_flush(f"      - {syn_id}", "warning")
    
    # CRITICAL CHECK
    if verification_rate < 100.0:
        error_msg = (
            f"CRITICAL ERROR: {len(missing_list)} synthetic images are NOT in filtered_no_leakage!\n"
            f"This indicates memorized data contamination. Training ABORTED."
        )
        log_and_flush(error_msg, "error")
        raise ValueError(error_msg)
    
    log_and_flush(f"\n✅✅✅ MEMORIZATION CHECK PASSED ✅✅✅")
    log_and_flush(f"   All {len(synthetic_ids):,} synthetic images are from filtered_no_leakage")
    log_and_flush(f"   No memorized images detected - Safe to proceed")
    
    # Statistics
    original_generated = len(list(Path("data/synthetic/train_only_generated").glob("*.jpg")))
    removed_count = original_generated - len(filtered_images)
    removal_rate = (removed_count / original_generated * 100) if original_generated > 0 else 0
    
    log_and_flush(f"\n📊 Memorization filtering statistics:")
    log_and_flush(f"   Original generated : {original_generated:,}")
    log_and_flush(f"   Removed (memorized): {removed_count:,} ({removal_rate:.1f}%)")
    log_and_flush(f"   Kept (filtered)    : {len(filtered_images):,} ({100-removal_rate:.1f}%)")
    log_and_flush(f"   Used in training   : {len(synthetic_ids):,}")
    
    stats = {
        'timestamp': datetime.now().isoformat(),
        'real_images': len(real_df),
        'synthetic_images': len(synthetic_df),
        'verified_synthetic': verified_count,
        'original_generated': original_generated,
        'removed_memorized': removed_count,
        'removal_rate': removal_rate,
        'verification_passed': True,
        'message': 'All synthetic images verified as non-memorized'
    }
    
    log_and_flush("="*80 + "\n")
    
    return stats


# ============================================================================
# DATA AUGMENTATION
# ============================================================================

def mixup_data(x, y, alpha=0.2, device='cuda'):
    """Apply Mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss function."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============================================================================
# DATASET
# ============================================================================

class HAM10000Dataset(Dataset):
    """HAM10000 Dataset with augmentation."""
    
    def __init__(self, csv_path: Path, image_dir: Path, transform=None, label_col: str = None):
        """
        Args:
            csv_path: Path to CSV file
            image_dir: Path to images directory
            transform: Transforms to apply
            label_col: Label column name
        """
        self.image_dir = image_dir
        self.transform = transform
        
        self.df = pd.read_csv(csv_path)
        
        # Find label column
        if label_col:
            self.label_col = label_col
        elif 'diagnosis' in self.df.columns:
            self.label_col = 'diagnosis'
        elif 'dx' in self.df.columns:
            self.label_col = 'dx'
        else:
            raise KeyError("No label column found in CSV")
        
        self.image_ids = self.df['image_id'].values
        self.labels = self.df[self.label_col].values
        
        log_and_flush(f"   Dataset loaded: {len(self):,} images from {csv_path.name}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        label = self.labels[idx]
        
        img_path = self.image_dir / f"{img_id}.jpg"
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            log_and_flush(f"Error loading image {img_path}: {e}", "error")
            raise
        
        if self.transform:
            image = self.transform(image)
        
        label_idx = CLASS_TO_IDX[label]
        
        return image, label_idx

    def get_labels(self):
        return [CLASS_TO_IDX[l] for l in self.labels]


# ============================================================================
# TRANSFORMS
# ============================================================================

def get_transforms(image_size: int = 224):
    """Get training and validation transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    # Aggressive augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(25),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        normalize
    ])
    
    # Standard validation
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize
    ])
    
    return train_transform, val_transform


def get_tta_transforms(image_size: int = 224):
    """Test-Time Augmentation transforms."""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    tta_transforms = [
        # Original
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize
        ]),
        # Horizontal flip
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            normalize
        ]),
        # Vertical flip
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            normalize
        ]),
        # Both flips
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            normalize
        ]),
        # Rotation
        transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            normalize
        ]),
        # Center crop
        transforms.Compose([
            transforms.Resize((int(image_size * 1.1), int(image_size * 1.1))),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ]),
    ]
    
    return tta_transforms


# ============================================================================
# MODEL BUILDER
# ============================================================================

def build_model(model_name: str, num_classes: int, device: torch.device):
    """Build individual model."""
    log_and_flush(f"\n   🧠 Building {model_name}...")
    
    try:
        if model_name == "resnet50":
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        
        else:
            # Use timm for all other models
            model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        log_and_flush(f"      Type: {CONFIG['models'][model_name]['type']}")
        log_and_flush(f"      Total params: {total_params:,}")
        log_and_flush(f"      Trainable: {trainable_params:,}")
        
        return model.to(device)
    
    except Exception as e:
        log_and_flush(f"      ❌ Error: {e}", "error")
        raise


# ============================================================================
# TRAINER
# ============================================================================

class AdvancedEnsembleTrainer:
    """Train ensemble of models with verification and advanced techniques."""
    
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.raw_data = Path("data/augmented")
        self.model_dir = Path("models/verified_ensemble")
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {}
        self.histories = {}
        self.memorization_stats = None
        
        log_and_flush("\n" + "="*80)
        log_and_flush("🚀 ADVANCED ENSEMBLE TRAINER")
        log_and_flush("="*80)
        log_and_flush(f"Device              : {self.device}")
        log_and_flush(f"Models              : {len(config['models'])}")
        log_and_flush(f"Memorization check  : {config['verify_memorization']}")
        log_and_flush(f"Advanced techniques : Model-specific configs")
        log_and_flush(f"   - TTA            : {config['use_tta']}")
        log_and_flush(f"   - Epochs         : {config['num_epochs']}")
        log_and_flush(f"Dataset             : data/augmented")

    def verify_data(self):
        """Verify data integrity and memorization."""
        if self.config['verify_memorization']:
            self.memorization_stats = verify_no_memorization(self.raw_data)
            
            # Save report
            report_path = self.model_dir / "memorization_verification_report.json"
            with open(report_path, 'w') as f:
                json.dump(self.memorization_stats, f, indent=2)
            
            log_and_flush(f"📄 Report saved: {report_path}")
        else:
            log_and_flush("⚠️ WARNING: Memorization verification disabled!", "warning")

    def load_data(self):
        """Load training and validation datasets."""
        log_and_flush("\n📥 Loading datasets...")
        
        train_transform, val_transform = get_transforms(self.config['image_size'])
        image_dir = self.raw_data / "images"
        
        self.train_dataset = HAM10000Dataset(
            csv_path=self.raw_data / "train.csv",
            image_dir=image_dir,
            transform=train_transform
        )
        
        self.val_dataset = HAM10000Dataset(
            csv_path=Path("data/raw") / "val.csv",
            image_dir=Path("data/raw") / "images",
            transform=val_transform
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=self.config['num_workers'],
            pin_memory=self.config['pin_memory'],
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=self.config['pin_memory']
        )
        
        log_and_flush(f"   Train: {len(self.train_dataset):,} images")
        log_and_flush(f"   Val  : {len(self.val_dataset):,} images")

    def compute_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced data."""
        log_and_flush("\n⚖️ Computing class weights...")
        
        train_labels = self.train_dataset.get_labels()
        class_counts = Counter(train_labels)
        
        total = len(train_labels)
        weights = []
        for i in range(self.config['num_classes']):
            count = class_counts.get(i, 1)
            weight = total / (self.config['num_classes'] * count)
            weights.append(weight)
        
        weights = torch.FloatTensor(weights)
        weights = weights / weights.sum() * self.config['num_classes']
        
        log_and_flush("   Class weights:")
        for cls, w in zip(CLASSES, weights.tolist()):
            log_and_flush(f"      {cls}: {w:.3f}")
        
        return weights.to(self.device)

    def train_single_model(self, model_name: str, model: nn.Module, 
                          criterion, optimizer, scheduler, type_config: dict):
        """Train a single model with model-type-specific techniques."""
        log_and_flush(f"\n{'='*80}")
        log_and_flush(f"🚀 Training {model_name.upper()}")
        log_and_flush(f"{'='*80}")
        
        best_val_acc = 0.0
        patience_counter = 0
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }
        
        for epoch in range(self.config['num_epochs']):
            # Training phase
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            
            for images, labels in tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}/{self.config['num_epochs']}",
                leave=False
            ):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Apply Mixup only if enabled for this model type
                if type_config['use_mixup'] and np.random.rand() < 0.5:
                    images, labels_a, labels_b, lam = mixup_data(
                        images, labels, self.config['mixup_alpha'],
                        device=self.device
                    )
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                loss.backward()
                
                # Apply gradient clipping only if enabled for this model type
                if type_config['use_gradient_clip']:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            train_loss = running_loss / total
            train_acc = correct / total
            
            # Validation phase
            model.eval()
            val_loss, val_acc = self.validate(model, criterion)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            lr = optimizer.param_groups[0]['lr']
            
            # Record history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Log progress
            log_and_flush(f"\n📌 Epoch {epoch+1}/{self.config['num_epochs']}")
            log_and_flush(f"   Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
            log_and_flush(f"   Val  : Loss={val_loss:.4f}, Acc={val_acc:.4f}")
            log_and_flush(f"   LR: {lr:.2e}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                log_and_flush(f"   ✅ New best! Val Acc: {val_acc:.4f}")
                
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'model_name': model_name
                }, self.model_dir / f"{model_name}_best.pth")
            else:
                patience_counter += 1
                log_and_flush(f"   ⏳ No improvement ({patience_counter}/{self.config['patience']})")
            
            # Early stopping
            if patience_counter >= self.config['patience']:
                log_and_flush(f"⚠️ Early stopping - Best Val Acc: {best_val_acc:.4f}")
                break
        
        log_and_flush(f"\n✅ {model_name} complete - Best: {best_val_acc:.4f}")
        return history, best_val_acc

    def validate(self, model: nn.Module, criterion):
        """Validate model."""
        running_loss, correct, total = 0.0, 0, 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        return running_loss / total, correct / total

    def train_all(self):
        """Train all models with model-specific hyperparameters."""
        self.load_data()
        class_weights = self.compute_class_weights()
        
        individual_results = {}
        
        for model_name in self.config['models'].keys():
            try:
                log_and_flush(f"\n")
                model = build_model(model_name, self.config['num_classes'], self.device)
                
                # Get model-specific config
                model_config = MODEL_SPECIFIC_CONFIG[model_name]
                model_type = self.config['models'][model_name]['type']
                
                log_and_flush(f"   📋 Using {model_name} optimized config:")
                log_and_flush(f"      Type: {model_type}")
                log_and_flush(f"      LR: {model_config['learning_rate']:.2e}")
                log_and_flush(f"      Mixup: {model_config['use_mixup']}")
                log_and_flush(f"      Label Smoothing: {model_config['label_smoothing']}")
                log_and_flush(f"      Gradient Clip: {model_config['use_gradient_clip']}")
                log_and_flush(f"      Ensemble Weight: {model_config['weight']}")
                
                # Create model-specific criterion with appropriate label smoothing
                criterion = nn.CrossEntropyLoss(
                    weight=class_weights,
                    label_smoothing=model_config['label_smoothing']
                )
                
                # Use model-specific learning rate
                optimizer = optim.AdamW(
                    model.parameters(),
                    lr=model_config['learning_rate'],
                    weight_decay=self.config['weight_decay']
                )
                
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode='min',
                    factor=0.5,
                    patience=model_config['scheduler_patience']
                )
                
                # Pass model-specific config to training
                history, best_acc = self.train_single_model(
                    model_name, model, criterion, optimizer, scheduler, model_config
                )
                
                self.models[model_name] = model
                self.histories[model_name] = history
                individual_results[model_name] = best_acc
                
                # Clear memory
                del model, optimizer, scheduler, criterion
                torch.cuda.empty_cache()
                
            except Exception as e:
                log_and_flush(f"❌ Failed to train {model_name}: {e}", "error")
                continue
        
        return individual_results

    def predict_with_tta(self, model: nn.Module, image_path: Path):
        """Predict with Test-Time Augmentation."""
        tta_transforms = get_tta_transforms(self.config['image_size'])
        
        image = Image.open(image_path).convert("RGB")
        predictions = []
        
        model.eval()
        with torch.no_grad():
            for transform in tta_transforms:
                img_tensor = transform(image).unsqueeze(0).to(self.device)
                output = model(img_tensor)
                pred = torch.softmax(output, dim=1).cpu().numpy()
                predictions.append(pred[0])
        
        return np.mean(predictions, axis=0)

    def evaluate_ensemble(self):
        """Evaluate ensemble on validation set."""
        log_and_flush("\n" + "="*80)
        log_and_flush("📊 EVALUATING ENSEMBLE")
        log_and_flush("="*80)
        
        # Load best models
        for model_name in self.models.keys():
            checkpoint_path = self.model_dir / f"{model_name}_best.pth"
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                self.models[model_name].load_state_dict(checkpoint['model_state_dict'])
                self.models[model_name].eval()
                log_and_flush(f"   ✅ Loaded {model_name}")
        
        all_preds = []
        all_labels = []
        
        val_image_dir = Path("data/raw") / "images"
        val_df = pd.read_csv(Path("data/raw") / "val.csv")
        label_col = 'dx' if 'dx' in val_df.columns else 'diagnosis'
        
        log_and_flush("\n🔮 Generating ensemble predictions...")
        
        for idx, row in tqdm(val_df.iterrows(), total=len(val_df), desc="Ensemble eval"):
            img_id = row['image_id']
            true_label = CLASS_TO_IDX[row[label_col]]
            img_path = val_image_dir / f"{img_id}.jpg"
            
            model_predictions = []
            
            for model_name, model in self.models.items():
                if self.config['use_tta']:
                    pred = self.predict_with_tta(model, img_path)
                else:
                    image = Image.open(img_path).convert("RGB")
                    transform = get_transforms(self.config['image_size'])[1]
                    img_tensor = transform(image).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        output = model(img_tensor)
                        pred = torch.softmax(output, dim=1).cpu().numpy()[0]
                
                model_predictions.append(pred)
            
            # Weighted ensemble using model-specific weights
            weights = [MODEL_SPECIFIC_CONFIG[m]['weight'] for m in self.models.keys()]
            ensemble_pred = np.average(model_predictions, axis=0, weights=weights)
            
            predicted_class = np.argmax(ensemble_pred)
            
            all_preds.append(predicted_class)
            all_labels.append(true_label)
        
        # Metrics
        accuracy = accuracy_score(all_labels, all_preds)
        
        log_and_flush(f"\n✅ ENSEMBLE VALIDATION ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Save predictions
        np.save(self.model_dir / "ensemble_val_preds.npy", all_preds)
        np.save(self.model_dir / "ensemble_val_labels.npy", all_labels)
        
        # Report
        report = classification_report(
            all_labels, all_preds,
            target_names=CLASSES,
            digits=4,
            output_dict=False
        )
        log_and_flush("\n📊 Per-class performance:\n" + report)
        
        # Save report
        with open(self.model_dir / "classification_report.txt", 'w') as f:
            f.write(report)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm)
        
        return accuracy

    def plot_confusion_matrix(self, cm):
        """Plot and save confusion matrix."""
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix - Ensemble Model')
        plt.colorbar()
        tick_marks = np.arange(len(CLASSES))
        plt.xticks(tick_marks, CLASSES, rotation=45)
        plt.yticks(tick_marks, CLASSES)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add text annotations
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')
        
        plt.tight_layout()
        plt.savefig(self.model_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        log_and_flush(f"📊 Confusion matrix saved")
        plt.close()


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main training pipeline."""
    log_and_flush("\n" + "="*80)
    log_and_flush("🏁 STARTING VERIFIED ENSEMBLE TRAINING PIPELINE")
    log_and_flush("="*80)
    log_and_flush(f"Log file: {LOG_FILE}\n")
    
    # Initialize trainer
    trainer = AdvancedEnsembleTrainer(CONFIG)
    
    # Step 0: Verify data integrity
    log_and_flush("\n" + "="*80)
    log_and_flush("STEP 0: DATA INTEGRITY VERIFICATION")
    log_and_flush("="*80)
    trainer.verify_data()
    
    # Step 1: Train individual models
    log_and_flush("\n" + "="*80)
    log_and_flush("STEP 1: TRAINING INDIVIDUAL MODELS")
    log_and_flush("="*80)
    individual_results = trainer.train_all()
    
    # Summary of individual results
    log_and_flush("\n" + "="*80)
    log_and_flush("📊 INDIVIDUAL MODEL RESULTS")
    log_and_flush("="*80)
    
    for model_type in ['cnn', 'transformer', 'hybrid']:
        log_and_flush(f"\n{model_type.upper()}:")
        for model_name, acc in individual_results.items():
            if CONFIG['models'][model_name]['type'] == model_type:
                log_and_flush(f"   {model_name}: {acc*100:.2f}%")
    
    # Step 2: Evaluate ensemble
    log_and_flush("\n" + "="*80)
    log_and_flush("STEP 2: ENSEMBLE EVALUATION")
    log_and_flush("="*80)
    ensemble_acc = trainer.evaluate_ensemble()
    
    # Final summary
    log_and_flush("\n" + "="*80)
    log_and_flush("✅ TRAINING COMPLETE - FINAL SUMMARY")
    log_and_flush("="*80)
    
    log_and_flush(f"\n🎯 ENSEMBLE ACCURACY: {ensemble_acc*100:.2f}%")
    log_and_flush(f"📈 Improvement: +{(ensemble_acc - max(individual_results.values()))*100:.2f}%")
    
    # Publication recommendation
    log_and_flush("\n" + "="*80)
    log_and_flush("📝 PUBLICATION RECOMMENDATION")
    log_and_flush("="*80)
    
    if ensemble_acc >= 0.95:
        log_and_flush("✅✅✅ EXCELLENT! ≥95%")
        log_and_flush("   → Submit to Medical Image Analysis (IF 10.9)")
    elif ensemble_acc >= 0.93:
        log_and_flush("✅✅ VERY GOOD! 93-95%")
        log_and_flush("   → Submit to Medical Image Analysis (IF 10.9)")
    elif ensemble_acc >= 0.90:
        log_and_flush("✅ GOOD! 90-93%")
        log_and_flush("   → Submit to AI in Medicine (IF 7.5)")
    else:
        log_and_flush("⚠️ <90%")
        log_and_flush("   → Submit to Computer Methods in Biomedicine (IF 6.1)")
    
    log_and_flush(f"\n💾 Models saved in: {trainer.model_dir}")
    log_and_flush(f"📄 Full log: {LOG_FILE}\n")


if __name__ == "__main__":
    main()
