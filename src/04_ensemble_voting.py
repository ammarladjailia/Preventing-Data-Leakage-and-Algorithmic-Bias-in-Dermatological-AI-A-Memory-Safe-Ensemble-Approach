import torch
import timm
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import logging

# Scientific Style
plt.style.use('seaborn-v0_8-paper')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_SCRIPT_ROOT = Path(__file__).resolve().parent.parent
CONFIG = {
    "raw_data": _SCRIPT_ROOT / 'data' / 'raw',
    "model_dir": _SCRIPT_ROOT / 'saved_models',
    "fig_dir": _SCRIPT_ROOT / 'figures_for_paper',
    "batch_size": 64,
    "num_workers": 12,
    "models": {
        "resnet50": 0.15, "tf_efficientnetv2_s": 0.15, "vit_base_patch16_224": 0.15,
        "coatnet_0_rw_224": 0.20, "convnext_small": 0.20, "maxvit_tiny_tf_224": 0.15
    }
}
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

class SkinLesionDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.img_dir / f"{row['image_id']}.jpg").convert('RGB')
        if self.transform: img = self.transform(img)
        return img, CLASS_TO_IDX[row['dx']]

def merge_and_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validation transforms & dataset
    val_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_ds = SkinLesionDataset(CONFIG["raw_data"] / 'val.csv', CONFIG["raw_data"] / 'images', val_tf)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"])

    # Load all ensemble models
    loaded_models, weights = [], []
    for name, weight in CONFIG["models"].items():
        m = timm.create_model(name, pretrained=False, num_classes=len(CLASSES)).to(device)
        m.load_state_dict(torch.load(CONFIG["model_dir"] / f"best_{name}.pth", map_location=device))
        m.eval(); loaded_models.append(m); weights.append(weight)
        logger.info(f"   Loaded {name} (weight={weight})")

    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(val_loader, desc="Soft Voting Ensemble"):
            imgs = imgs.to(device)
            probs = [torch.softmax(m(imgs), dim=1).cpu().numpy() for m in loaded_models]
            all_probs.extend(np.average(probs, axis=0, weights=weights))
            all_labels.extend(lbls.numpy())

    all_probs, all_labels = np.array(all_probs), np.array(all_labels)
    all_preds = np.argmax(all_probs, axis=1)

    # Output 1: Confusion Matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion_matrix(all_labels, all_preds, normalize='true'),
                annot=True, fmt=".2f", cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Final Ensemble Confusion Matrix (N=6)')
    plt.ylabel('True'); plt.xlabel('Predicted')
    plt.savefig(CONFIG["fig_dir"] / 'Figure3_Ensemble_CM.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Output 2: Metrics CSV
    report = classification_report(all_labels, all_preds, target_names=CLASSES, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(CONFIG["fig_dir"] / 'final_ensemble_metrics.csv')
    logger.info(f"✅ Full Ensemble Merger Complete. Reports saved to {CONFIG['fig_dir']}")

if __name__ == "__main__":
    merge_and_report()