#!/usr/bin/env python3
"""
Training script for Mask R-CNN methane plume detection using modern PyTorch/torchvision.
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
import torchvision.models.detection as detection
from PIL import Image
import rasterio
from pathlib import Path
import yaml
import argparse
import logging
from typing import Dict, List, Tuple, Optional
import json
from scipy import ndimage

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleMethaneDataset(Dataset):
    """Simplified dataset for methane detection."""
    
    def __init__(self, csv_file: str, data_dir: str, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # Load CSV and filter existing directories
        df = pd.read_csv(csv_file)
        self.data = df[df['id'].apply(lambda x: (self.data_dir / x).exists())].reset_index(drop=True)
        
        logger.info(f"Loaded {len(self.data)} samples")
        if 'has_plume' in self.data.columns:
            plume_counts = self.data['has_plume'].value_counts()
            logger.info(f"Plume distribution: {plume_counts.to_dict()}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        sample_id = row['id']
        sample_dir = self.data_dir / sample_id
        
        # Load hyperspectral image (stacking all available bands)
        image = self._load_hyperspectral_image(sample_dir)
        
        # Load mask and create target
        target = self._load_target(sample_dir, sample_id, row)
        
        if self.transform:
            image = self.transform(image)
        
        return image, target
    
    def _load_hyperspectral_image(self, sample_dir: Path) -> torch.Tensor:
        """Load hyperspectral image by stacking all available bands."""
        
        # Define all available hyperspectral bands in order
        band_files = [
            'mag1c.tif',                    # RGB composite (may have 3 bands)
            'TOA_AVIRIS_460nm.tif',         # Blue
            'TOA_AVIRIS_550nm.tif',         # Green
            'TOA_AVIRIS_640nm.tif',         # Red
            'TOA_AVIRIS_2004nm.tif',        # Near-infrared
            'TOA_AVIRIS_2109nm.tif',        # SWIR
            'TOA_AVIRIS_2310nm.tif',        # SWIR
            'TOA_AVIRIS_2350nm.tif',        # SWIR
            'TOA_AVIRIS_2360nm.tif',        # SWIR
            'TOA_WV3_SWIR1.tif',           # WorldView-3 SWIR bands
            'TOA_WV3_SWIR2.tif',
            'TOA_WV3_SWIR3.tif',
            'TOA_WV3_SWIR4.tif',
            'TOA_WV3_SWIR5.tif',
            'TOA_WV3_SWIR6.tif',
            'TOA_WV3_SWIR7.tif',
            'TOA_WV3_SWIR8.tif',
            'weight_mag1c.tif',            # Weight/quality band
        ]
        
        bands = []
        loaded_bands = []
        
        for band_file in band_files:
            band_path = sample_dir / band_file
            
            if band_path.exists():
                try:
                    with rasterio.open(band_path) as src:
                        # Read the band data
                        if src.count == 1:
                            # Single band file
                            band_data = src.read(1).astype(np.float32)
                            bands.append(band_data)
                            loaded_bands.append(band_file)
                        else:
                            # Multi-band file (like mag1c.tif might have RGB)
                            for i in range(src.count):
                                band_data = src.read(i + 1).astype(np.float32)
                                bands.append(band_data)
                                loaded_bands.append(f"{band_file}_band_{i+1}")
                                
                except Exception as e:
                    logger.warning(f"Failed to load {band_path}: {e}")
                    continue
        
        if len(bands) == 0:
            # No bands loaded - create dummy RGB
            logger.warning(f"No bands loaded for {sample_dir}, creating dummy RGB")
            return torch.zeros((3, 512, 512), dtype=torch.float32)
        
        # Stack all bands
        hyperspectral_image = np.stack(bands, axis=0)  # Shape: [num_bands, height, width]
        
        # Normalize hyperspectral data
        # Different normalization for different band types
        normalized_bands = []
        for i, (band_data, band_name) in enumerate(zip(bands, loaded_bands)):
            if 'TOA_' in band_name:
                # TOA (Top of Atmosphere) reflectance bands - typically 0-1 range
                normalized_band = np.clip(band_data / 10000.0, 0, 1)
            elif 'mag1c' in band_name:
                # RGB composite - typically 0-255 range
                normalized_band = np.clip(band_data / 255.0, 0, 1)
            elif 'weight' in band_name:
                # Weight bands - keep as is or normalize differently
                normalized_band = np.clip(band_data / band_data.max() if band_data.max() > 0 else band_data, 0, 1)
            else:
                # Default normalization
                normalized_band = np.clip(band_data / 10000.0, 0, 1)
            
            normalized_bands.append(normalized_band)
        
        # Stack normalized bands
        hyperspectral_image = np.stack(normalized_bands, axis=0)
        
        logger.info(f"Loaded {len(bands)} bands: {loaded_bands[:3]}..." if len(loaded_bands) > 3 else f"Loaded {len(bands)} bands: {loaded_bands}")
        
        return torch.from_numpy(hyperspectral_image).float()
    
    def _load_target(self, sample_dir: Path, sample_id: str, row: pd.Series) -> Dict[str, torch.Tensor]:
        """Load target information for Mask R-CNN."""
        mask_path = sample_dir / 'labelbinary.tif'
        
        # Load mask
        if mask_path.exists():
            try:
                with rasterio.open(mask_path) as src:
                    mask = src.read(1).astype(np.uint8)
            except Exception as e:
                logger.warning(f"Failed to load mask {mask_path}: {e}")
                mask = np.zeros((512, 512), dtype=np.uint8)
        else:
            mask = np.zeros((512, 512), dtype=np.uint8)
        
        # Find connected components
        labeled_mask, num_instances = ndimage.label(mask > 0)
        
        if num_instances == 0:
            # No instances
            return {
                'boxes': torch.zeros((0, 4), dtype=torch.float32),
                'labels': torch.zeros((0,), dtype=torch.int64),
                'masks': torch.zeros((0, mask.shape[0], mask.shape[1]), dtype=torch.uint8),
                'area': torch.zeros((0,), dtype=torch.float32),
                'iscrowd': torch.zeros((0,), dtype=torch.int64),
                'image_id': torch.tensor([hash(sample_id) % (2**31)], dtype=torch.int64)
            }
        
        # Extract instance information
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
        return {
            'boxes': torch.tensor(boxes, dtype=torch.float32),
            'labels': torch.ones((len(boxes),), dtype=torch.int64),  # All plumes = class 1
            'masks': torch.tensor(np.stack(masks), dtype=torch.uint8),
            'area': torch.tensor(areas, dtype=torch.float32),
            'iscrowd': torch.zeros((len(boxes),), dtype=torch.int64),
            'image_id': torch.tensor([hash(sample_id) % (2**31)], dtype=torch.int64)
        }

def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))

class HyperspectralToRGBAdapter(nn.Module):
    """
    Learnable adapter layer that converts hyperspectral images to 3-channel features optimized for methane detection.
    Uses a combination of 1x1 convolution (learnable linear combination) and optional
    attention mechanism to intelligently reduce dimensionality from N channels to 3.
    
    The adapter learns which spectral bands are most useful for methane detection 
    (typically SWIR/NIR bands where methane has strong absorption features).
    """
    def __init__(self, input_channels: int, use_attention: bool = True):
        super().__init__()
        self.input_channels = input_channels
        self.use_attention = use_attention
        
        # Main dimensionality reduction: learnable linear combination
        self.channel_reducer = nn.Conv2d(input_channels, 3, kernel_size=1, bias=False)
        
        # Optional: Channel attention to learn which spectral bands are most important
        if use_attention:
            self.attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),  # Global average pooling
                nn.Conv2d(input_channels, max(input_channels // 4, 1), 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(input_channels // 4, 1), input_channels, 1),
                nn.Sigmoid()
            )
        
        # Batch normalization to stabilize training
        self.bn = nn.BatchNorm2d(3)
        
        # Initialize weights intelligently
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Initialize weights for methane detection.
        Uses uniform initialization to let the model learn which spectral bands
        are most useful for methane detection (typically SWIR/NIR bands).
        """
        with torch.no_grad():
            # Use uniform initialization - let the model learn optimal spectral combinations
            # Methane has strong absorption features in SWIR (~1.65μm, ~2.3μm) and NIR ranges
            # The model will learn which bands are most important through training
            nn.init.xavier_uniform_(self.channel_reducer.weight, gain=0.02)
            
            # Optional: If you know which bands correspond to methane absorption wavelengths,
            # you could initialize those with slightly higher weights:
            # methane_sensitive_bands = slice(12, 16)  # Adjust based on your actual SWIR bands
            # self.channel_reducer.weight[:, methane_sensitive_bands, 0, 0] *= 1.5
            
            logger.info(f"Initialized hyperspectral adapter with uniform weights - model will learn optimal spectral combinations for methane detection")
    
    def forward(self, x):
        # Apply channel attention if enabled
        if self.use_attention:
            attention_weights = self.attention(x)
            x = x * attention_weights
        
        # Reduce dimensionality from N channels to 3
        x = self.channel_reducer(x)
        
        # Normalize
        x = self.bn(x)
        
        return x


def get_model(num_classes: int = 2, num_input_channels: int = 3):  # background + methane plume
    """Get Mask R-CNN model with modern torchvision and hyperspectral adapter."""
    # Load pre-trained model with RGB weights intact
    model = detection.maskrcnn_resnet50_fpn(weights=detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1)
    
    # If we have hyperspectral data, add adapter layer
    if num_input_channels != 3:
        logger.info(f"Creating hyperspectral adapter: {num_input_channels} → 3 channels")
        
        # Create adapter layer
        adapter = HyperspectralToRGBAdapter(num_input_channels, use_attention=True)
        
        # Wrap the backbone with our adapter
        original_backbone = model.backbone
        
        class AdaptedBackbone(nn.Module):
            def __init__(self, adapter, backbone):
                super().__init__()
                self.adapter = adapter
                self.backbone = backbone
            
            def forward(self, x):
                # Convert hyperspectral to RGB-like features
                x = self.adapter(x)
                # Feed to original backbone (which expects 3 channels)
                return self.backbone(x)
        
        model.backbone = AdaptedBackbone(adapter, original_backbone)
        logger.info("✅ Hyperspectral adapter added to model")
    
    # Replace classifier heads for our number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    
    # Replace mask predictor
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = detection.mask_rcnn.MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes
    )
    
    return model

def train_one_epoch(model, data_loader, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for i, (images, targets) in enumerate(data_loader):
        try:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                       for k, v in t.items()} for t in targets]
            
            # Forward pass
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            total_loss += losses.item()
            num_batches += 1
            
            if i % 10 == 0:
                logger.info(f'Epoch [{epoch}], Batch [{i}], Loss: {losses.item():.4f}')
                
        except Exception as e:
            logger.warning(f"Error in batch {i}: {e}")
            continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    logger.info(f'Epoch [{epoch}] completed. Average Loss: {avg_loss:.4f}')
    return avg_loss

def evaluate(model, data_loader, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for images, targets in data_loader:
            try:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v 
                           for k, v in t.items()} for t in targets]
                
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                total_loss += losses.item()
                num_batches += 1
                
            except Exception as e:
                logger.warning(f"Error in validation batch: {e}")
                continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    logger.info(f'Validation Loss: {avg_loss:.4f}')
    return avg_loss

def main():
    parser = argparse.ArgumentParser(description="Train Mask R-CNN for methane detection")
    parser.add_argument("--csv", required=True, help="Path to updated CSV file")
    parser.add_argument("--data-dir", required=True, help="Path to data directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--output-dir", default="./models", help="Output directory for models")
    parser.add_argument("--test-only", action="store_true", help="Only test data loading")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Data transforms - Skip ImageNet normalization for hyperspectral data
    # Normalization is already handled in the hyperspectral loading function
    transform = None  # We'll apply custom normalization in the data loader
    
    # Create datasets
    dataset = SimpleMethaneDataset(args.csv, args.data_dir, transform=None)  # Don't apply transform yet
    
    if len(dataset) == 0:
        logger.error("No samples found in dataset!")
        return
    
    # Determine number of input channels from first sample
    sample_image, _ = dataset[0]
    num_input_channels = sample_image.shape[0]
    logger.info(f"Detected {num_input_channels} input channels from hyperspectral data")
    
    # Now apply transform if needed (update dataset)
    dataset.transform = transform
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, 
        num_workers=0, collate_fn=collate_fn  # num_workers=0 for Windows
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, 
        num_workers=0, collate_fn=collate_fn
    )
    
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)} samples")
    
    if args.test_only:
        logger.info("Testing data loading...")
        for i, (images, targets) in enumerate(train_loader):
            logger.info(f"Batch {i+1}: {len(images)} images")
            if len(images) > 0:
                logger.info(f"Image shape: {images[0].shape}")
                logger.info(f"Target keys: {list(targets[0].keys())}")
                logger.info(f"Num instances: {len(targets[0]['labels'])}")
            if i >= 2:
                break
        logger.info("✅ Data loading test completed!")
        return
    
    # Create model with correct number of input channels
    model = get_model(num_classes=2, num_input_channels=num_input_channels)
    model.to(device)
    
    # Optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        
        # Validate
        val_loss = evaluate(model, val_loader, device)
        
        # Update learning rate
        lr_scheduler.step()
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = os.path.join(args.output_dir, 'best_mask_rcnn.pth')
            torch.save(model.state_dict(), model_path)
            logger.info(f"Saved best model to {model_path}")
        
        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f'mask_rcnn_epoch_{epoch}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, checkpoint_path)
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()

