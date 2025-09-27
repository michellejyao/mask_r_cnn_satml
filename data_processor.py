#!/usr/bin/env python3
"""
Data processor for Mask R-CNN methane plume detection.
Handles CSV filtering, data loading, and dataset creation.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import rasterio
from pathlib import Path
import yaml
import argparse
from PIL import Image
import logging
from typing import Dict, List, Tuple, Optional
import json

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MethaneDataset(Dataset):
    """
    PyTorch Dataset for methane plume detection using satellite imagery.
    
    Supports:
    - Multi-band satellite images (AVIRIS, WorldView-3)
    - Instance segmentation masks
    - Data augmentation
    - Balanced sampling
    """
    
    def __init__(self, 
                 csv_file: str,
                 data_dir: str,
                 image_bands: List[str] = None,
                 transform: Optional[transforms.Compose] = None,
                 include_negative_samples: bool = True,
                 max_samples_per_class: Optional[int] = None):
        """
        Initialize the dataset.
        
        Args:
            csv_file: Path to the CSV file with annotations
            data_dir: Path to the root data directory
            image_bands: List of image bands to load (e.g., ['mag1c.tif', 'TOA_AVIRIS_460nm.tif'])
            transform: Optional data augmentation transforms
            include_negative_samples: Whether to include samples without plumes
            max_samples_per_class: Maximum samples per class for balanced training
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.include_negative_samples = include_negative_samples
        
        # Default image bands to load
        if image_bands is None:
            self.image_bands = [
                'mag1c.tif',  # Main RGB-like composite
                'TOA_AVIRIS_460nm.tif',   # Blue
                'TOA_AVIRIS_550nm.tif',   # Green  
                'TOA_AVIRIS_640nm.tif',   # Red
                'TOA_AVIRIS_2004nm.tif',  # NIR
                'TOA_AVIRIS_2310nm.tif',  # SWIR
            ]
        else:
            self.image_bands = image_bands
            
        # Load and filter CSV data
        self.data = self._load_and_filter_csv(csv_file, max_samples_per_class)
        
        logger.info(f"Loaded {len(self.data)} samples")
        if 'has_plume' in self.data.columns:
            plume_counts = self.data['has_plume'].value_counts()
            logger.info(f"Plume distribution: {plume_counts.to_dict()}")
    
    def _load_and_filter_csv(self, csv_file: str, max_samples_per_class: Optional[int]) -> pd.DataFrame:
        """Load CSV and filter for existing directories."""
        df = pd.read_csv(csv_file)
        logger.info(f"Original CSV contains {len(df)} entries")
        
        # Filter for existing directories
        existing_mask = df['id'].apply(lambda x: (self.data_dir / x).exists())
        df_filtered = df[existing_mask].copy()
        
        removed_count = len(df) - len(df_filtered)
        if removed_count > 0:
            logger.warning(f"Removed {removed_count} entries with missing directories")
        
        # Filter by negative samples preference
        if not self.include_negative_samples and 'has_plume' in df_filtered.columns:
            df_filtered = df_filtered[df_filtered['has_plume'] == True]
            logger.info(f"Filtered to {len(df_filtered)} positive samples only")
        
        # Balance classes if requested
        if max_samples_per_class and 'has_plume' in df_filtered.columns:
            df_balanced = []
            for has_plume in [True, False]:
                class_df = df_filtered[df_filtered['has_plume'] == has_plume]
                if len(class_df) > max_samples_per_class:
                    class_df = class_df.sample(n=max_samples_per_class, random_state=42)
                df_balanced.append(class_df)
            df_filtered = pd.concat(df_balanced, ignore_index=True)
            logger.info(f"Balanced to {len(df_filtered)} total samples")
        
        return df_filtered.reset_index(drop=True)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Dictionary containing:
            - 'image': Multi-band image tensor [C, H, W]
            - 'mask': Instance segmentation mask [H, W] 
            - 'labels': Class labels [N] (1 for methane plume)
            - 'boxes': Bounding boxes [N, 4] in format [x1, y1, x2, y2]
            - 'area': Area of each instance [N]
            - 'iscrowd': Whether instance is crowd [N] (always 0)
            - 'image_id': Unique image identifier
        """
        row = self.data.iloc[idx]
        sample_id = row['id']
        sample_dir = self.data_dir / sample_id
        
        # Load multi-band image
        image = self._load_multiband_image(sample_dir)
        
        # Load mask and create target
        mask, target = self._load_mask_and_target(sample_dir, sample_id, row)
        
        # Apply transforms
        if self.transform:
            # Note: Custom transforms needed for multi-band images
            image, mask, target = self.transform(image, mask, target)
        
        return {
            'image': image,
            'mask': mask,
            **target
        }
    
    def _load_multiband_image(self, sample_dir: Path) -> torch.Tensor:
        """Load multi-band satellite image."""
        bands = []
        
        for band_file in self.image_bands:
            band_path = sample_dir / band_file
            
            if band_path.exists():
                try:
                    with rasterio.open(band_path) as src:
                        band_data = src.read(1).astype(np.float32)
                        # Normalize to 0-1 range (adjust based on your data)
                        band_data = np.clip(band_data / 10000.0, 0, 1)
                        bands.append(band_data)
                except Exception as e:
                    logger.warning(f"Failed to load {band_path}: {e}")
                    # Create dummy band
                    bands.append(np.zeros((512, 512), dtype=np.float32))
            else:
                logger.warning(f"Missing band file: {band_path}")
                # Create dummy band
                bands.append(np.zeros((512, 512), dtype=np.float32))
        
        # Stack bands and convert to tensor
        image = np.stack(bands, axis=0)  # [C, H, W]
        return torch.from_numpy(image).float()
    
    def _load_mask_and_target(self, sample_dir: Path, sample_id: str, row: pd.Series) -> Tuple[torch.Tensor, Dict]:
        """Load instance segmentation mask and create target dictionary."""
        mask_path = sample_dir / 'labelbinary.tif'
        
        if mask_path.exists():
            try:
                with rasterio.open(mask_path) as src:
                    mask = src.read(1).astype(np.uint8)
            except Exception as e:
                logger.warning(f"Failed to load mask {mask_path}: {e}")
                mask = np.zeros((512, 512), dtype=np.uint8)
        else:
            mask = np.zeros((512, 512), dtype=np.uint8)
        
        # Create target dictionary for Mask R-CNN
        target = self._mask_to_target(mask, sample_id, row)
        
        return torch.from_numpy(mask), target
    
    def _mask_to_target(self, mask: np.ndarray, sample_id: str, row: pd.Series) -> Dict[str, torch.Tensor]:
        """Convert mask to Mask R-CNN target format."""
        # Find connected components (instances)
        from scipy import ndimage
        labeled_mask, num_instances = ndimage.label(mask > 0)
        
        if num_instances == 0:
            # No instances found
            return {
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros((0,), dtype=torch.int64),
                'masks': torch.zeros((0, mask.shape[0], mask.shape[1]), dtype=torch.uint8),
                'area': torch.zeros((0,), dtype=torch.float32),
                'iscrowd': torch.zeros((0,), dtype=torch.int64),
                'image_id': torch.tensor([hash(sample_id) % (2**31)], dtype=torch.int64)
            }
        
        # Extract instances
        boxes = []
        masks = []
        areas = []
        
        for i in range(1, num_instances + 1):
            instance_mask = (labeled_mask == i).astype(np.uint8)
            
            # Get bounding box
            pos = np.where(instance_mask)
            if len(pos[0]) == 0:
                continue
                
            xmin, xmax = pos[1].min(), pos[1].max()
            ymin, ymax = pos[0].min(), pos[0].max()
            
            # Ensure valid box
            if xmax <= xmin or ymax <= ymin:
                continue
            
            boxes.append([xmin, ymin, xmax, ymax])
            masks.append(instance_mask)
            areas.append(float(instance_mask.sum()))
        
        if len(boxes) == 0:
            # No valid instances
            return {
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros((0,), dtype=torch.int64),
                'masks': torch.zeros((0, mask.shape[0], mask.shape[1]), dtype=torch.uint8),
                'area': torch.zeros((0,), dtype=torch.float32),
                'iscrowd': torch.zeros((0,), dtype=torch.int64),
                'image_id': torch.tensor([hash(sample_id) % (2**31)], dtype=torch.int64)
            }
        
        # Convert to tensors
        boxes = torch.tensor(boxes, dtype=torch.float32)
        masks = torch.tensor(np.stack(masks), dtype=torch.uint8)
        areas = torch.tensor(areas, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)  # All methane plumes = class 1
        iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)
        image_id = torch.tensor([hash(sample_id) % (2**31)], dtype=torch.int64)
        
        return {
            'boxes': boxes,
            'labels': labels,
            'masks': masks,
            'area': areas,
            'iscrowd': iscrowd,
            'image_id': image_id
        }

def update_csv_file(csv_file: str, data_dir: str, output_file: str = None) -> str:
    """
    Update CSV file to remove entries for non-existent directories.
    
    Args:
        csv_file: Path to original CSV file
        data_dir: Path to data directory
        output_file: Path for updated CSV (if None, overwrites original)
    
    Returns:
        Path to updated CSV file
    """
    if output_file is None:
        output_file = csv_file.replace('.csv', '_updated.csv')
    
    df = pd.read_csv(csv_file)
    data_path = Path(data_dir)
    
    logger.info(f"Original CSV: {len(df)} entries")
    
    # Filter for existing directories
    existing_mask = df['id'].apply(lambda x: (data_path / x).exists())
    df_filtered = df[existing_mask].copy()
    
    removed_count = len(df) - len(df_filtered)
    logger.info(f"Filtered CSV: {len(df_filtered)} entries ({removed_count} removed)")
    
    # Save updated CSV
    df_filtered.to_csv(output_file, index=False)
    logger.info(f"Updated CSV saved to: {output_file}")
    
    return output_file

def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))

def create_data_loaders(csv_file: str, 
                       data_dir: str,
                       config: Dict,
                       train_split: float = 0.8,
                       batch_size: int = 4,
                       num_workers: int = 2) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders.
    
    Args:
        csv_file: Path to CSV file
        data_dir: Path to data directory  
        config: Configuration dictionary
        train_split: Fraction of data for training
        batch_size: Batch size
        num_workers: Number of worker processes
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    
    # Load full dataset
    dataset = MethaneDataset(
        csv_file=csv_file,
        data_dir=data_dir,
        include_negative_samples=True,
        max_samples_per_class=config.get('max_samples_per_class')
    )
    
    # Split into train/val
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    
    logger.info(f"Created data loaders: {len(train_dataset)} train, {len(val_dataset)} val")
    
    return train_loader, val_loader

def analyze_dataset(csv_file: str, data_dir: str) -> Dict:
    """Analyze dataset and return statistics."""
    df = pd.read_csv(csv_file)
    data_path = Path(data_dir)
    
    # Check which directories exist
    existing_mask = df['id'].apply(lambda x: (data_path / x).exists())
    df_existing = df[existing_mask]
    
    stats = {
        'total_entries': len(df),
        'existing_directories': len(df_existing),
        'missing_directories': len(df) - len(df_existing),
        'has_plume_column': 'has_plume' in df.columns
    }
    
    if 'has_plume' in df_existing.columns:
        plume_counts = df_existing['has_plume'].value_counts()
        stats['plume_distribution'] = {str(k): int(v) for k, v in plume_counts.to_dict().items()}
        stats['positive_samples'] = int(plume_counts.get(True, 0))
        stats['negative_samples'] = int(plume_counts.get(False, 0))
    
    if 'difficulty' in df_existing.columns:
        difficulty_counts = df_existing['difficulty'].value_counts()
        stats['difficulty_distribution'] = {str(k): int(v) for k, v in difficulty_counts.to_dict().items()}
    
    return stats

def main():
    parser = argparse.ArgumentParser(description="Process methane detection dataset")
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    parser.add_argument("--data-dir", required=True, help="Path to data directory")
    parser.add_argument("--config", help="Path to config YAML file")
    parser.add_argument("--update-csv", action="store_true", help="Update CSV to remove missing directories")
    parser.add_argument("--analyze", action="store_true", help="Analyze dataset statistics")
    parser.add_argument("--test-loader", action="store_true", help="Test data loader")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for testing")
    
    args = parser.parse_args()
    
    # Load config if provided
    config = {}
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    if args.analyze:
        logger.info("Analyzing dataset...")
        stats = analyze_dataset(args.csv, args.data_dir)
        print(json.dumps(stats, indent=2))
    
    if args.update_csv:
        logger.info("Updating CSV file...")
        updated_csv = update_csv_file(args.csv, args.data_dir)
        print(f"Updated CSV saved to: {updated_csv}")
    
    if args.test_loader:
        logger.info("Testing data loader...")
        
        # Use updated CSV if it exists
        csv_file = args.csv
        if args.update_csv:
            csv_file = args.csv.replace('.csv', '_updated.csv')
        
        train_loader, val_loader = create_data_loaders(
            csv_file, args.data_dir, config, batch_size=args.batch_size
        )
        
        # Test loading a batch
        for batch_idx, batch in enumerate(train_loader):
            logger.info(f"Loaded batch {batch_idx + 1}")
            logger.info(f"Batch size: {len(batch)}")
            
            # Print sample info (batch is a tuple of samples)
            if len(batch) > 0:
                sample = batch[0]  # First sample in batch
                logger.info(f"Image shape: {sample['image'].shape}")
                logger.info(f"Number of instances: {len(sample['labels']) if 'labels' in sample else 0}")
                logger.info(f"Has plume: {len(sample['labels']) > 0 if 'labels' in sample else False}")
            
            if batch_idx >= 2:  # Only test a few batches
                break

if __name__ == "__main__":
    main()
