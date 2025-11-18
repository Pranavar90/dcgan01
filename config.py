"""
Configuration file for DCGAN training.
Contains all hyperparameters and settings.
"""

# Dataset configuration
DATA_DIR = "../data/landscapes"  # Relative path from app folder
IMAGE_SIZE = 64  # Target image size (64x64)
CHANNELS = 3  # RGB images

# Model architecture
LATENT_DIM = 100  # Dimension of noise vector (z)
GEN_FEATURES = 64  # Number of generator feature maps
DISC_FEATURES = 64  # Number of discriminator feature maps

# Training hyperparameters (defaults - can be overridden in app)
BATCH_SIZE = 128
NUM_EPOCHS = 50
LEARNING_RATE = 0.0002
BETA1 = 0.5  # Adam optimizer beta1 parameter
BETA2 = 0.999  # Adam optimizer beta2 parameter

# Training settings
NUM_WORKERS = 4  # Number of data loading workers
DEVICE = "cuda"  # "cuda" or "cpu"

# Output settings
OUTPUT_DIR = "outputs"
SAVE_INTERVAL = 5  # Save generated images every N epochs
CHECKPOINT_DIR = "checkpoints"

# Fixed noise for consistent image generation during training
NUM_SAMPLE_IMAGES = 64  # Number of images to generate for visualization

