"""
Dataset module for loading and preprocessing landscape images.
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class LandscapeDataset(Dataset):
    """
    Custom dataset for loading landscape images.
    
    Loads all JPG/PNG images from a directory, resizes them to 64x64,
    and normalizes pixel values to [-1, 1] range.
    """
    
    def __init__(self, data_dir, image_size=64):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to directory containing images
            image_size: Target size for resizing images (default: 64)
        """
        self.data_dir = data_dir
        self.image_size = image_size
        
        # Get all image file paths
        self.image_paths = []
        valid_extensions = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
        
        if not os.path.exists(data_dir):
            raise ValueError(f"Data directory '{data_dir}' does not exist!")
        
        for filename in os.listdir(data_dir):
            if filename.endswith(valid_extensions):
                self.image_paths.append(os.path.join(data_dir, filename))
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in '{data_dir}'!")
        
        # Define image transformations
        # Resize to target size, convert to tensor, normalize to [-1, 1]
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),  # Resize to 64x64
            transforms.ToTensor(),  # Convert PIL Image to tensor [0, 1]
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],  # Normalize to [-1, 1]
                std=[0.5, 0.5, 0.5]
            )
        ])
    
    def __len__(self):
        """Return the number of images in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get a single image by index.
        
        Args:
            idx: Index of the image
            
        Returns:
            Preprocessed image tensor of shape [3, 64, 64]
        """
        image_path = self.image_paths[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            # Return a black image if loading fails
            image = Image.new('RGB', (self.image_size, self.image_size))
        
        # Apply transformations
        image = self.transform(image)
        
        return image


def get_dataloader(data_dir, batch_size=128, image_size=64, num_workers=4):
    """
    Create a DataLoader for the landscape dataset.
    
    Args:
        data_dir: Path to directory containing images
        batch_size: Number of images per batch
        image_size: Target size for resizing images
        num_workers: Number of worker processes for data loading
        
    Returns:
        DataLoader instance
    """
    dataset = LandscapeDataset(data_dir, image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle for better training
        num_workers=num_workers,
        pin_memory=True  # Faster data transfer to GPU
    )
    return dataloader

