#!/usr/bin/env python3
"""
Script 02a: Fine-tune Stable Diffusion with LoRA on HAM10000 (Train-Only)
Anti-Data-Leakage Implementation
"""

import torch
import pandas as pd
from pathlib import Path
from PIL import Image
import logging
from datetime import datetime
from tqdm import tqdm
import random

from diffusers import StableDiffusionPipeline, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"logs/02a_finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DermoscopyDataset(Dataset):
    """Dataset for HAM10000 training images with captions."""

    def __init__(self, image_dir: Path, train_csv: Path, size: int = 512):
        self.image_dir = image_dir
        self.size = size

        # Charger metadata
        df = pd.read_csv(train_csv)
        self.image_ids = df["image_id"].tolist()
        self.labels = df["dx"].tolist() if "dx" in df.columns else df["diagnosis"].tolist()

        # Prompts par classe
        self.class_prompts = {
            "mel":   "dermoscopic photograph of melanoma skin lesion, medical image, clinical dermoscopy",
            "nv":    "dermoscopic photograph of benign melanocytic nevus, medical image, clinical dermoscopy",
            "bcc":   "dermoscopic photograph of basal cell carcinoma, medical image, clinical dermoscopy",
            "akiec": "dermoscopic photograph of actinic keratosis, medical image, clinical dermoscopy",
            "bkl":   "dermoscopic photograph of benign keratosis, medical image, clinical dermoscopy",
            "df":    "dermoscopic photograph of dermatofibroma, medical image, clinical dermoscopy",
            "vasc":  "dermoscopic photograph of vascular lesion, medical image, clinical dermoscopy"
        }

        logger.info(f"Dataset: {len(self.image_ids)} images loaded")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        label = self.labels[idx]

        # Charger image
        img_path = self.image_dir / f"{img_id}.jpg"
        image = Image.open(img_path).convert("RGB")
        image = image.resize((self.size, self.size), Image.LANCZOS)

        # Normaliser [-1, 1]
        image = torch.tensor(list(image.getdata())).reshape(self.size, self.size, 3)
        image = image.permute(2, 0, 1).float() / 127.5 - 1.0

        # Caption
        caption = self.class_prompts.get(label, "dermoscopic photograph of skin lesion, medical image")

        return {"image": image, "caption": caption}


class LoRAFineTuner:
    """Fine-tune Stable Diffusion with LoRA on dermoscopic images."""

    def __init__(
        self,
        model_name: str = "runwayml/stable-diffusion-v1-5",
        device: str = None,
        lora_rank: int = 4
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.raw_data = Path("data/raw")
        self.output_dir = Path("models/lora_dermoscopy")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 80)
        logger.info("🔧 LoRA FINE-TUNER FOR DERMOSCOPIC IMAGE GENERATION")
        logger.info("=" * 80)
        logger.info(f"Device    : {self.device}")
        logger.info(f"Model     : {self.model_name}")
        logger.info(f"LoRA rank : {self.lora_rank}")
        logger.info(f"Output    : {self.output_dir}")

    def load_models(self):
        """Load Stable Diffusion components."""
        logger.info("\n🧠 Loading Stable Diffusion components...")

        # Tokenizer et text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.model_name, subfolder="tokenizer"
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.model_name, subfolder="text_encoder"
        ).to(self.device)

        # UNet
        self.unet = UNet2DConditionModel.from_pretrained(
            self.model_name, subfolder="unet"
        ).to(self.device)

        # Scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.model_name, subfolder="scheduler"
        )

        # VAE (pour encoder les images)
        from diffusers import AutoencoderKL
        self.vae = AutoencoderKL.from_pretrained(
            self.model_name, subfolder="vae"
        ).to(self.device)

        # Freeze tout sauf LoRA
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)

        logger.info("✅ Models loaded and frozen")

    def setup_lora(self):
        """Setup LoRA layers on UNet using PEFT."""
        logger.info("\n🔧 Setting up LoRA layers with PEFT...")

        # Configuration LoRA pour UNet
        unet_lora_config = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )

        # Appliquer LoRA au UNet
        self.unet.add_adapter(unet_lora_config)

        # Nombre de paramètres entraînables
        trainable_params = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.unet.parameters())
        logger.info(f"✅ LoRA layers: {trainable_params:,} trainable / {total_params:,} total parameters")

    def train(
        self,
        num_epochs: int = 10,
        batch_size: int = 2,
        learning_rate: float = 1e-4,
        gradient_accumulation_steps: int = 4
    ):
        """Train LoRA layers."""
        logger.info("\n" + "=" * 80)
        logger.info("🚀 STARTING LoRA TRAINING")
        logger.info("=" * 80)

        # Dataset
        dataset = DermoscopyDataset(
            image_dir=self.raw_data / "images",
            train_csv=self.raw_data / "train.csv",
            size=512
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        # Optimizer - only trainable LoRA parameters
        lora_params = [p for p in self.unet.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(lora_params, lr=learning_rate, weight_decay=0.01)

        # Training loop
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch_idx, batch in enumerate(pbar):
                images = batch["image"].to(self.device)
                captions = batch["caption"]

                # Encode images to latents
                with torch.no_grad():
                    latents = self.vae.encode(images).latent_dist.sample()
                    latents = latents * self.vae.config.scaling_factor

                # Encode text
                text_inputs = self.tokenizer(
                    captions,
                    padding="max_length",
                    max_length=self.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                )
                with torch.no_grad():
                    text_embeddings = self.text_encoder(
                        text_inputs.input_ids.to(self.device)
                    )[0]

                # Add noise
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=self.device
                ).long()
                noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                # Predict noise
                noise_pred = self.unet(
                    noisy_latents, timesteps, encoder_hidden_states=text_embeddings
                ).sample

                # Loss
                loss = F.mse_loss(noise_pred, noise)
                loss = loss / gradient_accumulation_steps
                loss.backward()

                epoch_loss += loss.item() * gradient_accumulation_steps

                # Update weights
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                pbar.set_postfix({"loss": f"{loss.item() * gradient_accumulation_steps:.4f}"})

            avg_loss = epoch_loss / len(dataloader)
            logger.info(f"   Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")

            # Save checkpoint every 2 epochs
            if (epoch + 1) % 2 == 0:
                self.save_lora(f"checkpoint_epoch{epoch+1}")

        # Save final model
        self.save_lora("final")
        logger.info("\n✅ Training complete!")

    def save_lora(self, name: str):
        """Save LoRA weights using PEFT format."""
        save_dir = self.output_dir / f"lora_{name}"
        save_dir.mkdir(parents=True, exist_ok=True)
        self.unet.save_attn_procs(str(save_dir))
        logger.info(f"💾 Saved LoRA weights: {save_dir}")

    def run(self, num_epochs: int = 10, batch_size: int = 2):
        """Execute fine-tuning pipeline."""
        try:
            self.load_models()
            self.setup_lora()
            self.train(num_epochs=num_epochs, batch_size=batch_size)

            logger.info("\n" + "=" * 80)
            logger.info("✅ SUCCESS: LoRA fine-tuning complete")
            logger.info("=" * 80)

        except Exception as e:
            logger.error(f"\n❌ ERROR: {str(e)}", exc_info=True)
            raise


if __name__ == "__main__":
    finetuner = LoRAFineTuner()
    finetuner.run(num_epochs=10, batch_size=2)
