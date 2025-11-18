"""
Utility functions for saving images, plotting training progress, and other helpers.
"""

import os
import torch
import torch.nn as nn
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np


def save_image_grid(images, filepath, nrow=8, normalize=True):
    """
    Save a grid of images to a file.
    
    Args:
        images: Tensor of images [batch_size, channels, height, width]
        filepath: Path where to save the image grid
        nrow: Number of images per row in the grid
        normalize: Whether to normalize images to [0, 1] range
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    # Denormalize from [-1, 1] to [0, 1] if needed
    if normalize:
        images = (images + 1) / 2.0
        images = torch.clamp(images, 0, 1)
    
    # Create image grid and save
    grid = vutils.make_grid(images, nrow=nrow, padding=2, normalize=False)
    
    # Convert tensor to numpy array for matplotlib
    grid_np = grid.cpu().numpy().transpose((1, 2, 0))
    
    # Save using matplotlib
    plt.figure(figsize=(12, 12))
    plt.imshow(grid_np)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight', pad_inches=0)
    plt.close()


def tensor_to_image(tensor, normalize=True):
    """
    Convert a tensor to a numpy array for display.
    
    Args:
        tensor: Image tensor [C, H, W] or [B, C, H, W]
        normalize: Whether to denormalize from [-1, 1] to [0, 1]
        
    Returns:
        Numpy array ready for display
    """
    if len(tensor.shape) == 4:
        # Batch of images - take first one
        tensor = tensor[0]
    
    # Denormalize if needed
    if normalize:
        tensor = (tensor + 1) / 2.0
        tensor = torch.clamp(tensor, 0, 1)
    
    # Convert to numpy and transpose
    img = tensor.cpu().detach().numpy().transpose((1, 2, 0))
    return img


def save_checkpoint(generator, discriminator, epoch, filepath):
    """
    Save model checkpoints.
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        epoch: Current epoch number
        filepath: Directory where to save checkpoints
    """
    os.makedirs(filepath, exist_ok=True)
    
    torch.save({
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
    }, os.path.join(filepath, 'generator.pth'))
    
    torch.save({
        'epoch': epoch,
        'discriminator_state_dict': discriminator.state_dict(),
    }, os.path.join(filepath, 'discriminator.pth'))


def load_checkpoint(generator, discriminator, filepath, device):
    """
    Load model checkpoints.
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        filepath: Directory containing checkpoints
        device: Device to load models on
        
    Returns:
        Epoch number from checkpoint, or 0 if not found
    """
    gen_path = os.path.join(filepath, 'generator.pth')
    disc_path = os.path.join(filepath, 'discriminator.pth')
    
    if os.path.exists(gen_path) and os.path.exists(disc_path):
        gen_checkpoint = torch.load(gen_path, map_location=device)
        disc_checkpoint = torch.load(disc_path, map_location=device)
        
        generator.load_state_dict(gen_checkpoint['generator_state_dict'])
        discriminator.load_state_dict(disc_checkpoint['discriminator_state_dict'])
        
        epoch = gen_checkpoint['epoch']
        return epoch
    else:
        return 0


def plot_training_progress(losses_g, losses_d, filepath):
    """
    Plot and save training loss curves.
    
    Args:
        losses_g: List of generator losses
        losses_d: List of discriminator losses
        filepath: Path where to save the plot
    """
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
    
    plt.figure(figsize=(10, 5))
    plt.plot(losses_g, label='Generator Loss', alpha=0.7)
    plt.plot(losses_d, label='Discriminator Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Losses')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()


def initialize_weights(model):
    """
    Initialize model weights using the DCGAN paper's method.
    Weights are initialized from a Normal distribution with mean=0, std=0.02.
    
    Args:
        model: PyTorch model to initialize
    """
    classname = model.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(model.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(model.weight.data, 1.0, 0.02)
        nn.init.constant_(model.bias.data, 0)

