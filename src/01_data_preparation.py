#!/usr/bin/env python3
"""
Script 01: Load and Stratified Split Dataset
Anti-Data-Leakage Implementation
Ensures zero overlap between train/val/test splits
Updated to handle HAM10000 metadata format with 'dx' column
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import logging
from datetime import datetime

# Create logs directory first
Path('logs').mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(
            f'logs/01_split_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        ),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DatasetSplitter:
    """Ensures zero data leakage during split"""
    
    # Mapping from dx codes to diagnosis names
    DX_MAP = {
        'mel': 'mel',      # Melanoma
        'nv': 'nv',        # Nevus
        'bcc': 'bcc',      # Basal cell carcinoma
        'akiec': 'akiec',  # Actinic keratosis
        'bkl': 'bkl',      # Benign keratosis
        'df': 'df',        # Dermatofibroma
        'vasc': 'vasc'     # Vascular
    }
    
    def __init__(self, raw_data_path: str = 'data/raw'):
        self.raw_data_path = Path(raw_data_path)
        self.split_path = Path('data/split_info')
        self.split_path.mkdir(parents=True, exist_ok=True)
        
        logger.info("="*80)
        logger.info("🔒 INITIALIZATION: Anti-Data-Leakage Splitter")
        logger.info("="*80)
    
    def load_metadata(self) -> pd.DataFrame:
        """Load HAM10000 metadata"""
        try:
            metadata_file = self.raw_data_path / 'HAM10000_metadata.csv'
            df = pd.read_csv(metadata_file)
            logger.info(f"✅ Metadata loaded: {len(df)} images")
            logger.info(f"   Columns: {list(df.columns)}")
            
            # Create 'diagnosis' column from 'dx' if it doesn't exist
            if 'diagnosis' not in df.columns and 'dx' in df.columns:
                df['diagnosis'] = df['dx']
                logger.info("   ℹ️  Created 'diagnosis' column from 'dx' column")
            
            return df
        except FileNotFoundError:
            logger.error(f"❌ File not found: {metadata_file}")
            raise
    
    def verify_images_exist(self, df: pd.DataFrame) -> pd.DataFrame:
        """Verify images exist before split"""
        image_dir = self.raw_data_path / 'images'
        
        if not image_dir.exists():
            logger.error(f"❌ Images directory not found: {image_dir}")
            raise FileNotFoundError(f"Images not found: {image_dir}")
        
        existing_images = {f.stem for f in image_dir.glob('*.jpg')}
        logger.info(f"   Images found: {len(existing_images)}")
        
        df_valid = df[df['image_id'].isin(existing_images)].copy()
        
        if len(df_valid) < len(df):
            logger.warning(f"   ⚠️  {len(df) - len(df_valid)} images missing")
        
        return df_valid
    
    def stratified_split(self, df: pd.DataFrame, 
                        train_size: float = 0.70,
                        val_size: float = 0.15,
                        test_size: float = 0.15,
                        random_state: int = 42) -> tuple:
        """Stratified split maintaining diagnosis distribution"""
        logger.info("\n" + "="*80)
        logger.info("📊 STRATIFIED SPLIT (70/15/15)")
        logger.info("="*80)
        
        # Verify diagnosis column exists
        if 'diagnosis' not in df.columns:
            logger.error("❌ 'diagnosis' column not found in metadata")
            raise ValueError("'diagnosis' column required for stratification")
        
        # Split 1: Train vs (Val+Test)
        train_df, temp_df = train_test_split(
            df,
            train_size=train_size,
            test_size=val_size + test_size,
            stratify=df['diagnosis'],
            random_state=random_state
        )
        
        # Split 2: Val vs Test
        val_test_ratio = val_size / (val_size + test_size)
        val_df, test_df = train_test_split(
            temp_df,
            train_size=val_test_ratio,
            stratify=temp_df['diagnosis'],
            random_state=random_state
        )
        
        logger.info(f"✅ TRAIN: {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
        logger.info(f"✅ VAL  : {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
        logger.info(f"✅ TEST : {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    def verify_no_overlap(self, train_df: pd.DataFrame, 
                         val_df: pd.DataFrame, 
                         test_df: pd.DataFrame) -> bool:
        """Verify ZERO overlap between splits"""
        logger.info("\n" + "="*80)
        logger.info("🔐 VERIFICATION: No Intersection")
        logger.info("="*80)
        
        train_ids = set(train_df['image_id'])
        val_ids = set(val_df['image_id'])
        test_ids = set(test_df['image_id'])
        
        train_val_overlap = len(train_ids & val_ids)
        train_test_overlap = len(train_ids & test_ids)
        val_test_overlap = len(val_ids & test_ids)
        
        if train_val_overlap > 0:
            logger.error(f"❌ LEAKAGE: {train_val_overlap} images in Train AND Val")
            return False
        else:
            logger.info("✅ Train ∩ Val = 0 (CLEAN)")
        
        if train_test_overlap > 0:
            logger.error(f"❌ LEAKAGE: {train_test_overlap} images in Train AND Test")
            return False
        else:
            logger.info("✅ Train ∩ Test = 0 (CLEAN)")
        
        if val_test_overlap > 0:
            logger.error(f"❌ LEAKAGE: {val_test_overlap} images in Val AND Test")
            return False
        else:
            logger.info("✅ Val ∩ Test = 0 (CLEAN)")
        
        logger.info("✅ CONCLUSION: Zero leakage - Splits fully isolated")
        return True
    
    def save_splits(self, train_df: pd.DataFrame,
                   val_df: pd.DataFrame,
                   test_df: pd.DataFrame):
        """Save splits to separate CSV files"""
        logger.info("\n" + "="*80)
        logger.info("💾 SAVING SPLITS")
        logger.info("="*80)
        
        raw_data = Path('data/raw')
        raw_data.mkdir(parents=True, exist_ok=True)
        
        files = {
            'train.csv': train_df,
            'val.csv': val_df,
            'test.csv': test_df
        }
        
        for filename, df in files.items():
            filepath = raw_data / filename
            df.to_csv(filepath, index=False)
            logger.info(f"✅ Saved: {filepath} ({len(df)} images)")
    
    def run(self):
        """Execute complete pipeline"""
        try:
            df = self.load_metadata()
            df = self.verify_images_exist(df)
            train_df, val_df, test_df = self.stratified_split(df)
            
            if not self.verify_no_overlap(train_df, val_df, test_df):
                raise RuntimeError("❌ Data leakage detected - STOP")
            
            self.save_splits(train_df, val_df, test_df)
            
            logger.info("\n" + "="*80)
            logger.info("✅ SUCCESS: Pipeline completed without error")
            logger.info("="*80)
            
        except Exception as e:
            logger.error(f"\n❌ ERROR: {str(e)}", exc_info=True)
            raise

if __name__ == "__main__":
    splitter = DatasetSplitter(raw_data_path='data/raw')
    splitter.run()
