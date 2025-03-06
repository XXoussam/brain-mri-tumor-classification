# Brain Tumor Detection using Deep Learning

This project implements a deep learning solution for detecting brain tumors in MRI images using Convolutional Neural Networks (CNN). The system includes data preprocessing, augmentation, and multiple CNN architectures for accurate tumor detection.

## 🎯 Project Overview

The project aims to assist medical professionals in the early detection of brain tumors through automated analysis of MRI scans. It uses advanced deep learning techniques to classify brain MRI images into two categories:
- Tumorous (Yes)
- Non-tumorous (No)

## 🔧 Technical Stack

- **Python 3.x**
- **Key Libraries**:
  - TensorFlow/Keras (Deep Learning)
  - OpenCV (Image Processing)
  - NumPy (Numerical Operations)
  - Pandas (Data Manipulation)
  - Matplotlib/Seaborn (Visualization)
  - imutils (Image Processing Utilities)

## 📁 Project Structure

```
.
├── brain_tumor_dataset/
│   ├── yes/         # Tumorous MRI images
│   └── no/          # Non-tumorous MRI images
├── augmented_data/
│   ├── yes/         # Augmented tumorous images
│   └── no/          # Augmented non-tumorous images
└── deep_labo.py     # Main project file
```

## 🚀 Features

1. **Data Preprocessing**
   - Image format standardization
   - Grayscale conversion
   - Gaussian blur application
   - Thresholding
   - Morphological operations (Erosion and Dilation)
   - Contour detection and cropping

2. **Data Augmentation**
   - Rotation
   - Width/Height shifts
   - Shear transformation
   - Brightness adjustment
   - Horizontal/Vertical flips

3. **Model Architectures**
   - Custom CNN
   - Improved CNN with advanced architecture
   - Transfer Learning options

4. **Training Features**
   - Learning rate scheduling
   - Early stopping
   - Model checkpointing
   - Comprehensive training history visualization

## 🛠️ Setup and Usage

1. **Environment Setup**
   ```bash
   pip install tensorflow opencv-python numpy pandas matplotlib seaborn imutils
   ```

2. **Data Preparation**
   - Place your MRI images in the respective directories:
     - Tumorous images in `brain_tumor_dataset/yes/`
     - Non-tumorous images in `brain_tumor_dataset/no/`

3. **Running the Project**
   ```python
   python deep_labo.py
   ```

## 📊 Data Processing Pipeline

1. **Image Preprocessing**
   - The `crop_brain_tumor()` function processes each image through:
     - BGR to Grayscale conversion
     - Gaussian blur application
     - Binary thresholding
     - Contour detection
     - ROI extraction

2. **Data Augmentation**
   - The `augmented_data()` function creates additional training samples using:
     - Random rotations (±10 degrees)
     - Width/Height shifts (±10%)
     - Shear transformations
     - Brightness variations
     - Image flips

## 🧠 Model Architecture

The project implements five different deep learning models for brain tumor detection:

1. **Basic CNN Model**
   - Sequential architecture with basic convolutional layers
   - Input shape: (224, 224, 3)
   - Layers:
     - Multiple Conv2D layers with ReLU activation
     - MaxPooling2D layers
     - Dropout for regularization
     - Dense layers for final classification
   - Suitable for initial baseline performance

2. **Improved CNN Model**
   - Enhanced CNN architecture with deeper layers
   - Features:
     - Increased number of filters
     - Batch normalization after convolutions
     - Advanced dropout patterns
     - Multiple dense layers
   - Optimized for better feature extraction

3. **VGG19 Transfer Learning**
   - Pre-trained VGG19 architecture
   - Features:
     - Frozen base layers from VGG19
     - Custom top layers for classification
     - Global Average Pooling
     - Dense layers with dropout
   - Leverages ImageNet pre-trained weights

4. **Fine-tuned VGG19**
   - Modified VGG19 architecture with fine-tuning
   - Features:
     - Unfrozen last few convolutional blocks
     - Custom classification head
     - Optimized for brain tumor specific features
     - Advanced regularization techniques

5. **Ensemble Model**
   - Combines predictions from multiple models
   - Features:
     - Weighted averaging of model predictions
     - Voting mechanism for final classification
     - Improved robustness and accuracy
   - Reduces individual model biases

Each model is trained with different hyperparameters and optimization strategies:
- Learning rates: Adaptive using ReduceLROnPlateau
- Optimizers: Adam and SGD with momentum
- Loss function: Binary cross-entropy
- Metrics: Accuracy, AUC-ROC, Precision, Recall

## 📈 Performance Monitoring

The project includes comprehensive visualization tools:
- Training/validation accuracy curves
- Loss tracking
- Learning rate monitoring
- Confusion matrix generation
- ROC curve analysis

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- Original implementation in the deep_labo.py file

## 📚 References

- Research papers and resources used in developing this solution
- Dataset sources and acknowledgments 