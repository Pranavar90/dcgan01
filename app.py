"""
Streamlit app for DCGAN training and image generation.
Run with: streamlit run app.py
"""

import os
import sys
import torch
import torch.nn as nn
from torch import optim
import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Import project modules
import config
from models import Generator, Discriminator
from dataset import get_dataloader
from utils import (
    save_image_grid,
    save_checkpoint,
    load_checkpoint,
    plot_training_progress,
    initialize_weights,
    tensor_to_image
)

# Page configuration
st.set_page_config(
    page_title="DCGAN Landscape Generator",
    page_icon="🎨",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stProgress > div > div > div {
        background-color: #1f77b4;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'generator' not in st.session_state:
    st.session_state.generator = None
    st.session_state.discriminator = None
    st.session_state.device = None
    st.session_state.training_in_progress = False
    st.session_state.current_epoch = 0

# Title
st.markdown('<h1 class="main-header">🎨 DCGAN Landscape Generator</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choose a page", ["🏠 Home", "🚀 Train Model", "🎨 Generate Images", "📊 View Progress"])

# Initialize device
if torch.cuda.is_available():
    torch.cuda.set_device(0)  # Force GPU device 0
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")
st.session_state.device = device

# Display device info
st.sidebar.info(f"🖥️ Device: **{str(device).upper()}**")

# Home page
if page == "🏠 Home":
    st.header("Welcome to DCGAN Landscape Generator!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📖 About")
        st.write("""
        This is a Deep Convolutional Generative Adversarial Network (DCGAN) 
        application for generating landscape images.
        
        **Features:**
        - Train your own DCGAN model
        - Generate landscape images from random noise
        - Monitor training progress
        - Save and load model checkpoints
        """)
    
    with col2:
        st.subheader("🚀 Quick Start")
        st.write("""
        1. **Prepare Dataset**: Place your landscape images (JPG/PNG) in 
           `../data/landscapes/` folder
        
        2. **Train Model**: Go to "Train Model" page and configure hyperparameters
        
        3. **Generate Images**: After training, use "Generate Images" to create 
           new landscapes
        
        4. **View Progress**: Check training losses and generated samples
        """)
    
    st.markdown("---")
    st.subheader("📁 Dataset Status")
    
    data_dir = config.DATA_DIR
    if os.path.exists(data_dir):
        image_count = len([f for f in os.listdir(data_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if image_count > 0:
            st.success(f"✅ Found {image_count} images in dataset")
        else:
            st.warning("⚠️ Dataset folder exists but contains no images")
    else:
        st.error(f"❌ Dataset folder not found at: {data_dir}")
        st.info("Please create the folder and add your landscape images.")
    
    # Check for existing checkpoints
    checkpoint_dir = config.CHECKPOINT_DIR
    if os.path.exists(checkpoint_dir):
        gen_path = os.path.join(checkpoint_dir, 'generator.pth')
        disc_path = os.path.join(checkpoint_dir, 'discriminator.pth')
        if os.path.exists(gen_path) and os.path.exists(disc_path):
            checkpoint = torch.load(gen_path, map_location='cpu')
            epoch = checkpoint.get('epoch', 0)
            st.info(f"📦 Found saved model checkpoint (Epoch {epoch})")

# Train Model page
elif page == "🚀 Train Model":
    st.header("🚀 Train DCGAN Model")
    
    # Check if dataset exists
    data_dir = config.DATA_DIR
    if not os.path.exists(data_dir):
        st.error(f"❌ Dataset folder not found: {data_dir}")
        st.stop()
    
    image_count = len([f for f in os.listdir(data_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    if image_count == 0:
        st.error(f"❌ No images found in {data_dir}")
        st.stop()
    
    st.success(f"✅ Found {image_count} images in dataset")
    
    # Training parameters
    st.subheader("⚙️ Training Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        batch_size = st.slider("Batch Size", 16, 256, config.BATCH_SIZE, 16)
        num_epochs = st.slider("Number of Epochs", 1, 200, config.NUM_EPOCHS, 1)
        learning_rate = st.slider("Learning Rate", 0.00001, 0.001, 
                                 config.LEARNING_RATE, 0.00001, format="%.5f")
    
    with col2:
        gen_features = st.slider("Generator Features", 32, 128, config.GEN_FEATURES, 16)
        disc_features = st.slider("Discriminator Features", 32, 128, config.DISC_FEATURES, 16)
        save_interval = st.slider("Save Interval (epochs)", 1, 20, config.SAVE_INTERVAL, 1)
    
    with col3:
        use_cpu = st.checkbox("Force CPU (even if GPU available)", False)
        num_workers = st.slider("Data Loader Workers", 0, 8, min(4, os.cpu_count() or 1), 1)
    
    # Training device
    if use_cpu:
        train_device = torch.device("cpu")
    else:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)  # Force GPU device 0
            train_device = torch.device("cuda:0")
        else:
            train_device = torch.device("cpu")
    
    # Load existing model option
    load_existing = st.checkbox("Load existing checkpoint (if available)", False)
    
    # Start training button
    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        if st.session_state.training_in_progress:
            st.warning("⚠️ Training is already in progress!")
        else:
            st.session_state.training_in_progress = True
            
            # Initialize models
            with st.spinner("Initializing models..."):
                generator = Generator(
                    latent_dim=config.LATENT_DIM,
                    gen_features=gen_features,
                    channels=config.CHANNELS
                ).to(train_device)
                
                discriminator = Discriminator(
                    disc_features=disc_features,
                    channels=config.CHANNELS
                ).to(train_device)
                
                # Initialize weights
                generator.apply(initialize_weights)
                discriminator.apply(initialize_weights)
                
                # Load checkpoint if requested
                start_epoch = 0
                if load_existing:
                    start_epoch = load_checkpoint(generator, discriminator, 
                                                 config.CHECKPOINT_DIR, train_device)
                    if start_epoch > 0:
                        st.info(f"📦 Loaded checkpoint from epoch {start_epoch}")
            
            # Store models in session state
            st.session_state.generator = generator
            st.session_state.discriminator = discriminator
            
            # Setup training
            criterion = nn.BCELoss()
            optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate, 
                                    betas=(config.BETA1, config.BETA2))
            optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate,
                                    betas=(config.BETA1, config.BETA2))
            
            # Load dataset
            with st.spinner("Loading dataset..."):
                try:
                    dataloader = get_dataloader(
                        data_dir=data_dir,
                        batch_size=batch_size,
                        image_size=config.IMAGE_SIZE,
                        num_workers=num_workers
                    )
                except Exception as e:
                    st.error(f"Error loading dataset: {e}")
                    st.session_state.training_in_progress = False
                    st.stop()
            
            # Fixed noise for visualization
            fixed_noise = torch.randn(config.NUM_SAMPLE_IMAGES, config.LATENT_DIM, 
                                     device=train_device)
            
            # Training loop
            real_label = 1.0
            fake_label = 0.0
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            loss_placeholder = st.empty()
            image_placeholder = st.empty()
            
            losses_g = []
            losses_d = []
            
            for epoch in range(start_epoch, start_epoch + num_epochs):
                epoch_loss_g = 0.0
                epoch_loss_d = 0.0
                
                for batch_idx, real_images in enumerate(dataloader):
                    batch_size_actual = real_images.size(0)
                    real_images = real_images.to(train_device)
                    
                    # Train Discriminator
                    discriminator.zero_grad()
                    
                    # Real images
                    label = torch.full((batch_size_actual, 1), real_label * 0.9, 
                                      device=train_device)
                    output_real = discriminator(real_images)
                    loss_d_real = criterion(output_real, label)
                    loss_d_real.backward()
                    
                    # Fake images
                    noise = torch.randn(batch_size_actual, config.LATENT_DIM, 
                                      device=train_device)
                    fake_images = generator(noise)
                    label.fill_(fake_label)
                    output_fake = discriminator(fake_images.detach())
                    loss_d_fake = criterion(output_fake, label)
                    loss_d_fake.backward()
                    
                    loss_d = loss_d_real + loss_d_fake
                    optimizer_d.step()
                    
                    # Train Generator
                    generator.zero_grad()
                    label.fill_(real_label)
                    output = discriminator(fake_images)
                    loss_g = criterion(output, label)
                    loss_g.backward()
                    optimizer_g.step()
                    
                    epoch_loss_g += loss_g.item()
                    epoch_loss_d += loss_d.item()
                
                # Average losses
                avg_loss_g = epoch_loss_g / len(dataloader)
                avg_loss_d = epoch_loss_d / len(dataloader)
                losses_g.append(avg_loss_g)
                losses_d.append(avg_loss_d)
                
                # Update progress
                progress = (epoch + 1 - start_epoch) / num_epochs
                progress_bar.progress(progress)
                status_text.text(f"Epoch {epoch + 1}/{start_epoch + num_epochs} | "
                               f"G Loss: {avg_loss_g:.4f} | D Loss: {avg_loss_d:.4f}")
                
                # Display losses
                with loss_placeholder.container():
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(losses_g, label='Generator Loss', alpha=0.7)
                    ax.plot(losses_d, label='Discriminator Loss', alpha=0.7)
                    ax.set_xlabel('Epoch')
                    ax.set_ylabel('Loss')
                    ax.set_title('Training Losses')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                
                # Generate and display images
                if (epoch + 1) % save_interval == 0 or epoch == start_epoch + num_epochs - 1:
                    with torch.no_grad():
                        fake_samples = generator(fixed_noise)
                        # Display first 16 images
                        display_samples = fake_samples[:16]
                        
                        with image_placeholder.container():
                            st.subheader(f"Generated Images (Epoch {epoch + 1})")
                            fig, axes = plt.subplots(4, 4, figsize=(12, 12))
                            for i, ax in enumerate(axes.flat):
                                if i < len(display_samples):
                                    img = tensor_to_image(display_samples[i])
                                    ax.imshow(img)
                                    ax.axis('off')
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close()
                        
                        # Save to file
                        save_image_grid(fake_samples, 
                                      os.path.join(config.OUTPUT_DIR, 
                                                  f'epoch_{epoch+1:04d}.png'))
                
                # Save checkpoint
                save_checkpoint(generator, discriminator, epoch + 1, 
                              config.CHECKPOINT_DIR)
                st.session_state.current_epoch = epoch + 1
            
            # Training complete
            st.session_state.training_in_progress = False
            st.success("✅ Training completed!")
            
            # Save final loss plot
            plot_training_progress(losses_g, losses_d,
                                 os.path.join(config.OUTPUT_DIR, 'training_losses.png'))
            
            st.balloons()

# Generate Images page
elif page == "🎨 Generate Images":
    st.header("🎨 Generate Landscape Images")
    
    # Check if model exists
    checkpoint_dir = config.CHECKPOINT_DIR
    gen_path = os.path.join(checkpoint_dir, 'generator.pth')
    
    if not os.path.exists(gen_path):
        st.error("❌ No trained model found. Please train a model first.")
        st.info("Go to 'Train Model' page to train a new model.")
        st.stop()
    
    # Load model
    if st.session_state.generator is None:
        with st.spinner("Loading generator model..."):
            generator = Generator(
                latent_dim=config.LATENT_DIM,
                gen_features=config.GEN_FEATURES,
                channels=config.CHANNELS
            ).to(device)
            
            checkpoint = torch.load(gen_path, map_location=device)
            generator.load_state_dict(checkpoint['generator_state_dict'])
            # Make sure model is on the selected device and in eval mode
            generator.to(device)
            generator.eval()
            st.session_state.generator = generator
            st.success("✅ Model loaded successfully!")
    
    st.subheader("⚙️ Generation Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        num_images = st.slider("Number of Images", 1, 64, 16, 1)
        seed = st.number_input("Random Seed (0 for random)", 0, 1000000, 0)
    
    with col2:
        grid_cols = st.slider("Grid Columns", 2, 8, 4, 1)
        use_seed = st.checkbox("Use fixed seed", False)
    
    if st.button("🎨 Generate Images", type="primary", use_container_width=True):
        generator = st.session_state.generator
        # Ensure generator is on the same device as the noise tensor
        try:
            generator.to(device)
        except Exception:
            # If moving fails for some reason, re-instantiate and load from checkpoint
            with st.spinner("Moving model to device failed, reloading checkpoint..."):
                generator = Generator(
                    latent_dim=config.LATENT_DIM,
                    gen_features=config.GEN_FEATURES,
                    channels=config.CHANNELS
                ).to(device)
                checkpoint = torch.load(gen_path, map_location=device)
                generator.load_state_dict(checkpoint['generator_state_dict'])
                generator.to(device)
                generator.eval()
                st.session_state.generator = generator
        
        # Set seed if requested
        if use_seed and seed > 0:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        # Generate images
        with st.spinner("Generating images..."):
            with torch.no_grad():
                noise = torch.randn(num_images, config.LATENT_DIM, device=device)
                fake_images = generator(noise)
        
        # Display images
        st.subheader("✨ Generated Images")
        
        # Convert to display format
        images_to_show = []
        for img in fake_images:
            img_np = tensor_to_image(img)
            images_to_show.append(img_np)
        
        # Create grid
        rows = (num_images + grid_cols - 1) // grid_cols
        fig, axes = plt.subplots(rows, grid_cols, figsize=(grid_cols * 3, rows * 3))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, ax in enumerate(axes.flat):
            if i < len(images_to_show):
                ax.imshow(images_to_show[i])
                ax.axis('off')
            else:
                ax.axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        # Download option
        st.success(f"✅ Generated {num_images} images!")

# View Progress page
elif page == "📊 View Progress":
    st.header("📊 Training Progress")
    
    output_dir = config.OUTPUT_DIR
    
    # Check for training losses plot
    loss_plot_path = os.path.join(output_dir, 'training_losses.png')
    if os.path.exists(loss_plot_path):
        st.subheader("📈 Training Losses")
        st.image(loss_plot_path, use_container_width=True)
    else:
        st.info("No training loss plot found. Train a model first.")
    
    # Display generated image grids
    st.subheader("🖼️ Generated Image Grids")
    
    if os.path.exists(output_dir):
        image_files = sorted([f for f in os.listdir(output_dir) 
                            if f.startswith('epoch_') and f.endswith('.png')])
        
        if image_files:
            selected_image = st.selectbox("Select epoch to view", image_files)
            if selected_image:
                image_path = os.path.join(output_dir, selected_image)
                st.image(image_path, use_container_width=True)
        else:
            st.info("No generated images found. Train a model first.")
    else:
        st.info("Output directory not found. Train a model first.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        DCGAN Landscape Generator | Built with PyTorch & Streamlit
    </div>
""", unsafe_allow_html=True)

