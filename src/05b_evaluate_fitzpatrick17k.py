import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import timm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import logging
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# --- SCIENTIFIC CONFIGURATION ---
plt.style.use('seaborn-v0_8-paper')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_SCRIPT_ROOT = Path(__file__).resolve().parent.parent

CONFIG = {
    "external_data_root": _SCRIPT_ROOT / 'data' / 'fitzpatrick17k',
    "fig_dir": _SCRIPT_ROOT / 'figures_for_paper_new',  # CORRIGÉ
    "model_dir": _SCRIPT_ROOT / 'saved_models_new',     # CORRIGÉ
    "batch_size": 128,
    "num_workers": 12,
    "models": {
        "resnet50": 0.15,
        "tf_efficientnetv2_s": 0.15,
        "vit_base_patch16_224": 0.15,
        "coatnet_0_rw_224": 0.20,
        "convnext_small": 0.20,
        "maxvit_tiny_tf_224": 0.15
    }
}

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Mapping from Fitzpatrick17k label names to HAM10000 short codes
FITZ_TO_HAM = {
    'actinic keratosis': 'akiec',
    'squamous cell carcinoma': 'akiec',
    'basal cell carcinoma': 'bcc',
    'basal cell carcinoma morpheiform': 'bcc',
    'solid cystic basal cell carcinoma': 'bcc',
    'seborrheic keratosis': 'bkl',
    'dermatofibroma': 'df',
    'melanoma': 'mel',
    'malignant melanoma': 'mel',
    'superficial spreading melanoma ssm': 'mel',
    'lentigo maligna': 'mel',
    'nevocytic nevus': 'nv',
    'congenital nevus': 'nv',
    'halo nevus': 'nv',
    'becker nevus': 'nv',
}

class FitzpatrickDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.df['dx'] = self.df['label'].map(FITZ_TO_HAM)
        self.df = self.df.dropna(subset=['dx']).reset_index(drop=True)
        self.df = self.df[self.df['md5hash'].apply(
            lambda h: (img_dir / f"{h}.jpg").exists()
        )].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        logger.info(f"Fitzpatrick dataset: {len(self.df)} samples matched.")

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.img_dir / f"{row['md5hash']}.jpg"
        image = Image.open(img_path).convert('RGB')
        label = CLASS_TO_IDX[row['dx']]
        fitzpatrick_type = row['fitzpatrick_scale']
        if self.transform: image = self.transform(image)
        return image, label, fitzpatrick_type

class ExternalValidator:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        CONFIG["fig_dir"].mkdir(parents=True, exist_ok=True)  # CORRIGÉ : Création du dossier
        self.test_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def run_external_test(self):
        logger.info("🚀 Starting External Validation on Fitzpatrick17k...")
        dataset = FitzpatrickDataset(CONFIG["external_data_root"] / 'fitzpatrick17k.csv', 
                                    CONFIG["external_data_root"] / 'images', self.test_tf)
        loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"])

        loaded_models = []
        weights = []
        for m_name, weight in CONFIG["models"].items():
            model = timm.create_model(m_name, pretrained=False, num_classes=len(CLASSES)).to(self.device)
            model.load_state_dict(torch.load(CONFIG["model_dir"] / f"best_{m_name}.pth"))
            model.eval()
            loaded_models.append(model)
            weights.append(weight)

        all_probs, all_labels, all_types = [], [], []
        with torch.no_grad():
            for images, labels, f_types in tqdm(loader, desc="Inference"):
                images = images.to(self.device)
                
                # CORRIGÉ : Inférence avec AMP pour éviter le crash OOM
                with torch.cuda.amp.autocast():
                    batch_probs = [torch.softmax(m(images), dim=1).cpu().numpy() for m in loaded_models]
                
                ensemble_batch = np.average(batch_probs, axis=0, weights=weights)
                all_probs.extend(ensemble_batch)
                all_labels.extend(labels.numpy())
                all_types.extend(f_types.numpy())

        return np.array(all_probs), np.array(all_labels), np.array(all_types)

    def analyze_fairness(self, probs, labels, f_types):
        """Analyzes performance across different skin types (Fitzpatrick 1-6)."""
        preds = np.argmax(probs, axis=1)
        results = []
        
        for f_type in range(1, 7):
            idx = np.where(f_types == f_type)[0]
            if len(idx) > 0:
                acc = accuracy_score(labels[idx], preds[idx])
                results.append({'Skin_Type': f"Type {f_type}", 'Accuracy': acc, 'Count': len(idx)})
        
        df_fairness = pd.DataFrame(results)
        df_fairness.to_csv(CONFIG["fig_dir"] / 'external_fairness_analysis.csv', index=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df_fairness, x='Skin_Type', y='Accuracy', palette='viridis')
        plt.axhline(y=accuracy_score(labels, preds), color='red', linestyle='--', label='Global External Avg')
        plt.title('External Validation: Ensemble Accuracy by Skin Phototype (Fitzpatrick)', fontsize=14)
        plt.ylim(0, 1.0)
        plt.ylabel('Accuracy')
        plt.legend()
        plt.savefig(CONFIG["fig_dir"] / 'Figure5_External_Fairness.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Fairness analysis saved to {CONFIG['fig_dir']}")

if __name__ == "__main__":
    validator = ExternalValidator()
    probs, labels, f_types = validator.run_external_test()
    validator.analyze_fairness(probs, labels, f_types)