# DCGAN Landscape Generator - Streamlit App

A user-friendly web application for training and using DCGAN models to generate landscape images.

## Features

- 🚀 **Interactive Training**: Train DCGAN models with customizable hyperparameters
- 🎨 **Image Generation**: Generate landscape images from trained models
- 📊 **Progress Monitoring**: View training losses and generated samples in real-time
- 💾 **Model Management**: Save and load model checkpoints
- 🖥️ **Local Web Interface**: Runs locally in your browser

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the App

1. Make sure your dataset is in the correct location:
   - Place landscape images (JPG/PNG) in `../data/landscapes/` folder
   - The app folder should be at the same level as the `data` folder

2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. The app will open in your default web browser at `http://localhost:8501`

## Usage

### 1. Home Page
- Check dataset status
- View quick start guide
- See if saved models exist

### 2. Train Model Page
- Configure hyperparameters using sliders:
  - Batch size, epochs, learning rate
  - Generator/Discriminator features
  - Save interval
- Option to load existing checkpoint
- Real-time training progress with loss plots
- Generated images displayed during training

### 3. Generate Images Page
- Load trained model
- Configure generation settings:
  - Number of images
  - Grid layout
  - Random seed (optional)
- Generate and view new landscape images

### 4. View Progress Page
- View training loss curves
- Browse generated image grids from different epochs

## Project Structure

```
app/
├── app.py           # Main Streamlit application
├── config.py        # Configuration and hyperparameters
├── models.py        # Generator and Discriminator models
├── dataset.py       # Dataset loading and preprocessing
├── utils.py         # Utility functions
├── requirements.txt # Python dependencies
└── README.md        # This file

../data/
└── landscapes/      # Your landscape images go here

outputs/             # Generated images (created automatically)
checkpoints/         # Saved models (created automatically)
```

## Notes

- The app runs locally - no internet connection needed after installation
- Training can take a while depending on your hardware
- GPU is recommended for faster training (automatically detected)
- All outputs are saved in the `outputs/` and `checkpoints/` folders

## Troubleshooting

- **Dataset not found**: Make sure `../data/landscapes/` exists and contains images
- **Model not loading**: Train a model first or check checkpoint files exist
- **Out of memory**: Reduce batch size in training parameters
- **Slow training**: Use GPU if available, or reduce number of workers

