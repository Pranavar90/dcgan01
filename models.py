"""
DCGAN Generator and Discriminator models.
Based on the paper: "Unsupervised Representation Learning with Deep Convolutional GANs"
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    DCGAN Generator network.
    
    Takes a random noise vector (z) of size LATENT_DIM and generates
    a 64x64 RGB image through a series of transposed convolutions.
    
    Architecture:
    - Input: [batch_size, LATENT_DIM, 1, 1]
    - Output: [batch_size, 3, 64, 64]
    """
    
    def __init__(self, latent_dim=100, gen_features=64, channels=3):
        """
        Initialize the Generator.
        
        Args:
            latent_dim: Dimension of input noise vector (default: 100)
            gen_features: Number of feature maps in generator (default: 64)
            channels: Number of output channels (RGB = 3)
        """
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Build the generator network
        # Each layer doubles the spatial size and halves the number of channels
        self.main = nn.Sequential(
            # Input: [batch, latent_dim, 1, 1]
            # Output: [batch, gen_features*8, 4, 4]
            nn.ConvTranspose2d(
                latent_dim, gen_features * 8, 
                kernel_size=4, stride=1, padding=0, bias=False
            ),
            nn.BatchNorm2d(gen_features * 8),
            nn.ReLU(True),
            
            # Input: [batch, gen_features*8, 4, 4]
            # Output: [batch, gen_features*4, 8, 8]
            nn.ConvTranspose2d(
                gen_features * 8, gen_features * 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(gen_features * 4),
            nn.ReLU(True),
            
            # Input: [batch, gen_features*4, 8, 8]
            # Output: [batch, gen_features*2, 16, 16]
            nn.ConvTranspose2d(
                gen_features * 4, gen_features * 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(gen_features * 2),
            nn.ReLU(True),
            
            # Input: [batch, gen_features*2, 16, 16]
            # Output: [batch, gen_features, 32, 32]
            nn.ConvTranspose2d(
                gen_features * 2, gen_features,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(gen_features),
            nn.ReLU(True),
            
            # Input: [batch, gen_features, 32, 32]
            # Output: [batch, channels, 64, 64]
            nn.ConvTranspose2d(
                gen_features, channels,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.Tanh()  # Output in [-1, 1] range
        )
    
    def forward(self, input):
        """
        Forward pass through the generator.
        
        Args:
            input: Random noise tensor of shape [batch_size, latent_dim]
            
        Returns:
            Generated image tensor of shape [batch_size, channels, 64, 64]
        """
        # Reshape input to [batch_size, latent_dim, 1, 1] for ConvTranspose2d
        input = input.view(input.size(0), self.latent_dim, 1, 1)
        return self.main(input)


class Discriminator(nn.Module):
    """
    DCGAN Discriminator network.
    
    Takes a 64x64 RGB image and outputs a probability that the image is real.
    
    Architecture:
    - Input: [batch_size, 3, 64, 64]
    - Output: [batch_size, 1] (probability of being real)
    """
    
    def __init__(self, disc_features=64, channels=3):
        """
        Initialize the Discriminator.
        
        Args:
            disc_features: Number of feature maps in discriminator (default: 64)
            channels: Number of input channels (RGB = 3)
        """
        super(Discriminator, self).__init__()
        
        # Build the discriminator network
        # Each layer halves the spatial size and doubles the number of channels
        self.main = nn.Sequential(
            # Input: [batch, channels, 64, 64]
            # Output: [batch, disc_features, 32, 32]
            nn.Conv2d(
                channels, disc_features,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Input: [batch, disc_features, 32, 32]
            # Output: [batch, disc_features*2, 16, 16]
            nn.Conv2d(
                disc_features, disc_features * 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(disc_features * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Input: [batch, disc_features*2, 16, 16]
            # Output: [batch, disc_features*4, 8, 8]
            nn.Conv2d(
                disc_features * 2, disc_features * 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(disc_features * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Input: [batch, disc_features*4, 8, 8]
            # Output: [batch, disc_features*8, 4, 4]
            nn.Conv2d(
                disc_features * 4, disc_features * 8,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(disc_features * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Input: [batch, disc_features*8, 4, 4]
            # Output: [batch, 1, 1, 1]
            nn.Conv2d(
                disc_features * 8, 1,
                kernel_size=4, stride=1, padding=0, bias=False
            ),
            nn.Sigmoid()  # Output probability in [0, 1]
        )
    
    def forward(self, input):
        """
        Forward pass through the discriminator.
        
        Args:
            input: Image tensor of shape [batch_size, channels, 64, 64]
            
        Returns:
            Probability tensor of shape [batch_size, 1, 1, 1]
        """
        output = self.main(input)
        # Flatten to [batch_size, 1] for loss calculation
        return output.view(output.size(0), -1)

