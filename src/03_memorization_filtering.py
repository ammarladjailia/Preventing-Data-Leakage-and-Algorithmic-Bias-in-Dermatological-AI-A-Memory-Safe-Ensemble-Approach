import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from skimage.filters import threshold_otsu
from tqdm import tqdm
import shutil
import logging

plt.style.use('seaborn-v0_8-paper')

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AdvancedMemorizationDetector:
    """
    Hybrid memorization detector (70% semantic ResNet50 + 30% SSIM)
    with Otsu thresholding and publication-ready plots.
    """

    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Base paths
        self.data_root = Path('script/data')
        self.raw_data = self.data_root / 'raw'
        self.synthetic_dir = self.data_root / 'synthetic/train_only_generated'

        # IMPORTANT: dossier de sortie "officiel" pour le papier
        self.output_dir = self.data_root / 'synthetic/filtered_no_leakage'

        # Dossier des figures
        self.fig_dir = Path('script/figures_for_paper')

        for d in [self.output_dir, self.fig_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Encoder ResNet50
        logger.info(f"Loading ResNet50 encoder on {self.device}...")
        base_model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1
        ).to(self.device)
        self.encoder = nn.Sequential(*list(base_model.children())[:-1]).eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def get_features_batch(self, image_paths, batch_size=32):
        """GPU feature extraction."""
        features_list = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_tensors = []
            for p in batch_paths:
                img = Image.open(p).convert('RGB')
                batch_tensors.append(self.transform(img))
            batch_input = torch.stack(batch_tensors).to(self.device)
            with torch.no_grad():
                feat = self.encoder(batch_input).squeeze()
            features_list.append(feat.cpu())
        return torch.cat(features_list)

    def run(self):
        # 1. Chargement des données
        train_csv = self.raw_data / 'train.csv'
        if not train_csv.exists():
            raise FileNotFoundError(f"Reference file not found: {train_csv}")

        train_ids = pd.read_csv(train_csv)['image_id'].values
        real_image_paths = [
            p for p in (self.raw_data / 'images').glob('*.jpg')
            if p.stem in train_ids
        ]
        synth_image_paths = list(self.synthetic_dir.glob('*.jpg'))

        if not synth_image_paths:
            logger.error("No synthetic images found to analyze.")
            return

        # 2. Extraction de features
        logger.info(f"Extracting features for {len(real_image_paths)} real training images...")
        real_features = self.get_features_batch(real_image_paths).to(self.device)
        real_features = real_features / real_features.norm(dim=1, keepdim=True)

        logger.info(f"Extracting features for {len(synth_image_paths)} synthetic images...")
        synth_features = self.get_features_batch(synth_image_paths).to(self.device)
        synth_features = synth_features / synth_features.norm(dim=1, keepdim=True)

        # 3. Calcul des scores hybrides
        logger.info("Computing hybrid similarity scores...")
        final_results = []

        sim_matrix = torch.mm(synth_features, real_features.t())  # [N, M]

        for i, s_path in enumerate(tqdm(synth_image_paths,
                                        desc="Finalizing Hybrid Scores")):
            max_cos_sim, top_idx = torch.max(sim_matrix[i], dim=0)
            max_cos_sim = max_cos_sim.item()
            r_path = real_image_paths[top_idx.item()]

            # SSIM sur la meilleure paire
            img_s = np.array(Image.open(s_path).convert('L').resize((256, 256)))
            img_r = np.array(Image.open(r_path).convert('L').resize((256, 256)))
            structural_sim = ssim(img_s, img_r)

            hybrid_score = 0.7 * max_cos_sim + 0.3 * structural_sim

            final_results.append({
                'id': s_path.stem,
                'path': str(s_path),
                'score': hybrid_score,
            })

        # 4. Seuil adaptatif (Otsu)
        df = pd.DataFrame(final_results)
        adaptive_tau = threshold_otsu(df['score'].values)
        df['is_memorized'] = df['score'] > adaptive_tau

        # 5. Sauvegarde des métadonnées + images retenues
        df.to_csv(self.output_dir / 'memorization_metadata.csv', index=False)

        for _, row in df[~df['is_memorized']].iterrows():
            src = Path(row['path'])
            dst = self.output_dir / f"{row['id']}.jpg"
            shutil.copy2(src, dst)

        # 6. Figures
        self.generate_plots(df, adaptive_tau)

        logger.info("Analysis Complete.")
        logger.info(f"Adaptive Threshold found: {adaptive_tau:.4f}")
        logger.info(f"Clean images saved: {len(df[~df['is_memorized']])} to {self.output_dir}")

    def generate_plots(self, df, tau):
        # Distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df['score'], kde=True, color='teal', bins=40)
        plt.axvline(tau, color='crimson', linestyle='--',
                    label=f'Otsu Threshold: {tau:.3f}')
        plt.title('Hybrid Similarity Score Distribution (Semantic + Structural)')
        plt.xlabel('Hybrid Score ($S_{hybrid}$)')
        plt.ylabel('Image Count')
        plt.legend()
        plt.savefig(self.fig_dir / 'hybrid_distribution.png', dpi=300)

        # Courbe de rétention
        thresholds = np.linspace(df['score'].min(), df['score'].max(), 100)
        retention = [len(df[df['score'] <= t]) / len(df) * 100 for t in thresholds]

        plt.figure(figsize=(10, 6))
        plt.plot(thresholds, retention, color='navy', linewidth=2)
        plt.axvline(tau, color='crimson', label='Adaptive Cutoff')
        plt.title('Data Retention Sensitivity Analysis')
        plt.xlabel('Similarity Threshold')
        plt.ylabel('Percentage of Images Retained (%)')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(self.fig_dir / 'retention_sensitivity.png', dpi=300)


if __name__ == "__main__":
    detector = AdvancedMemorizationDetector()
    detector.run()
