#!/usr/bin/env python3
"""
Script 02b: Generate Synthetic Images using Fine-tuned LoRA model
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import logging
from datetime import datetime
from tqdm import tqdm

from diffusers import StableDiffusionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(f"logs/02b_generate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LoRASyntheticGenerator:
    """Generate synthetic dermoscopic images using fine-tuned LoRA model."""

    def __init__(
        self,
        model_name: str = "runwayml/stable-diffusion-v1-5",
        lora_path: str = "models/lora_dermoscopy/lora_final",
        device: str = None
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model_name = model_name
        self.lora_path = Path(lora_path)
        self.output_dir = Path("data/synthetic/train_only_generated")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 80)
        logger.info("🎨 LoRA SYNTHETIC GENERATOR FOR DERMOSCOPY")
        logger.info("=" * 80)
        logger.info(f"Device : {self.device}")
        logger.info(f"LoRA   : {self.lora_path}")

        self.class_prompts = {
            "mel":   "dermoscopic photograph of melanoma skin lesion, medical image, clinical dermoscopy, high quality",
            "nv":    "dermoscopic photograph of benign melanocytic nevus, medical image, clinical dermoscopy, high quality",
            "bcc":   "dermoscopic photograph of basal cell carcinoma, medical image, clinical dermoscopy, high quality",
            "akiec": "dermoscopic photograph of actinic keratosis, medical image, clinical dermoscopy, high quality",
            "bkl":   "dermoscopic photograph of benign keratosis, medical image, clinical dermoscopy, high quality",
            "df":    "dermoscopic photograph of dermatofibroma, medical image, clinical dermoscopy, high quality",
            "vasc":  "dermoscopic photograph of vascular lesion, medical image, clinical dermoscopy, high quality"
        }

        self.negative_prompt = "blurry, low quality, cartoon, drawing, painting, text, watermark, animal, landscape, face"

    def load_pipeline(self):
        """Load Stable Diffusion pipeline with LoRA weights."""
        logger.info("\n🧠 Loading pipeline with LoRA weights...")

        self.pipeline = StableDiffusionPipeline.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False
        ).to(self.device)

        # Load LoRA weights from directory
        if self.lora_path.exists() and self.lora_path.is_dir():
            self.pipeline.unet.load_attn_procs(str(self.lora_path))
            logger.info(f"✅ LoRA weights loaded from {self.lora_path}")
        elif self.lora_path.with_suffix('.pt').exists():
            # Fallback: try old .pt format
            lora_state_dict = torch.load(self.lora_path.with_suffix('.pt'), map_location=self.device)
            self.pipeline.unet.load_attn_procs(lora_state_dict)
            logger.info(f"✅ LoRA weights loaded from {self.lora_path.with_suffix('.pt')}")
        else:
            logger.warning(f"⚠️ LoRA weights not found: {self.lora_path}")
            logger.warning("   Using base model (no fine-tuning)")

        self.pipeline.enable_attention_slicing()

    def generate(self, n_per_class: int = 400, batch_size: int = 4):
        """Generate synthetic images for each class."""
        logger.info("\n" + "=" * 80)
        logger.info("🎨 GENERATING SYNTHETIC DERMOSCOPIC IMAGES")
        logger.info("=" * 80)

        self.load_pipeline()

        all_images = []
        meta_rows = []

        for cls in sorted(self.class_prompts.keys()):
            prompt = self.class_prompts[cls]
            logger.info(f"\n   Class '{cls}': generating {n_per_class} images")

            with torch.no_grad():
                pbar = tqdm(range(0, n_per_class, batch_size), desc=f"Class {cls}")
                for i in pbar:
                    current_bs = min(batch_size, n_per_class - i)

                    result = self.pipeline(
                        prompt=[prompt] * current_bs,
                        negative_prompt=[self.negative_prompt] * current_bs,
                        height=512,
                        width=512,
                        num_inference_steps=30,
                        guidance_scale=7.5
                    )

                    for img in result.images:
                        img_resized = img.resize((600, 450), Image.LANCZOS)
                        arr = np.array(img_resized).astype(np.uint8)
                        all_images.append(arr)

                        idx = len(all_images) - 1
                        meta_rows.append({
                            "synthetic_id": idx,
                            "target_class": cls,
                            "method": "lora_diffusion"
                        })

        logger.info(f"\n✅ Total images generated: {len(all_images)}")

        # Save metadata
        meta_df = pd.DataFrame(meta_rows)
        meta_df.to_csv(self.output_dir / "synthetic_metadata.csv", index=False)

        # Save images
        logger.info("\n💾 Saving images...")
        for i, arr in enumerate(tqdm(all_images, desc="Saving")):
            img = Image.fromarray(arr)
            img.save(self.output_dir / f"synthetic_{i:05d}.jpg", quality=95)

        logger.info(f"✅ Saved to {self.output_dir}")

    def run(self, n_per_class: int = 400):
        try:
            self.generate(n_per_class=n_per_class)
            logger.info("\n✅ SUCCESS: Generation complete")
        except Exception as e:
            logger.error(f"\n❌ ERROR: {str(e)}", exc_info=True)
            raise


if __name__ == "__main__":
    generator = LoRASyntheticGenerator()
    generator.run(n_per_class=400)
