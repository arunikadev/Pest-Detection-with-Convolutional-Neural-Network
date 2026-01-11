# Pest Detection with Convolutional Neural Network

This project is an implementation of a **Convolutional Neural Network (CNN)** model for classifying plant pest images into two categories: **invasive** (invasive pests) and **noninvasive** (non-invasive pests).

## 📋 Description

This model is built using PyTorch to detect and classify pests based on images. The dataset is split into training and testing data, processed with various augmentation techniques to improve model performance.

## 🎯 Objectives

- Build a CNN model for binary classification of plant pests
- Achieve high accuracy in distinguishing between invasive and non-invasive pests
- Implement data augmentation techniques to improve model generalization

## 📊 Dataset

The dataset consists of pest images categorized into 2 classes:
- **invasive**: Dangerous invasive pests
- **noninvasive**: Less harmful non-invasive pests

### Dataset Structure
```
data/
├── train/
│   ├── invasive/
│   └── noninvasive/
└── test/
    ├── invasive/
    └── noninvasive/
```

## 🔧 Preprocessing & Data Augmentation

### Training Data
- **Random Rotation**: 15 degrees
- **Random Resized Crop**: 64x64 pixels (scale 0.7-1.0)
- **Random Horizontal Flip**: Random horizontal flipping
- **ToTensor**: Convert to PyTorch tensor

### Testing Data
- **Resize**: 70 pixels
- **Center Crop**: 64x64 pixels
- **ToTensor**: Convert to PyTorch tensor

### Configuration
- **Batch Size**: 128
- **Crop Size**: 64x64 pixels
- **Input Shape**: (128, 3, 64, 64) - RGB images

## 🏗️ Model Architecture

The model uses a **Custom CNN** architecture with the following structure:

### Convolutional Layers
```
Conv Block 1: 3 → 8 channels
Conv Block 2: 8 → 16 channels
Conv Block 3: 16 → 32 channels
Conv Block 4: 32 → 64 channels
Flatten Layer
```

### Fully Connected Layers
```
Linear Block 1: 1024 → 256 (Dropout: 0.1)
Linear Block 2: 256 → 2 (LogSoftmax activation)
```

**Total Parameters**: Compact model with efficient architecture

## ⚙️ Training Configuration

- **Loss Function**: NLLLoss (Negative Log Likelihood)
- **Optimizer**: AdamW with learning rate 0.001
- **Device**: CUDA (GPU) if available
- **Callbacks**: Early stopping with patience of 4 epochs

## 📈 Training Results

The model was trained for multiple epochs with the following results:

### Best Performance Metrics
- **Best Test Accuracy**: **88.00%** (Epoch 34)
- **Best Test Loss**: 0.2777

### Training Progress (Selected Epochs)
| Epoch | Train Loss | Test Loss | Train Acc | Test Acc |
|-------|-----------|-----------|-----------|----------|
| 3     | 0.6882    | 0.6745    | 0.6100    | 0.6900   |
| 10    | 0.4361    | 0.4383    | 0.7950    | 0.8050   |
| 20    | 0.3610    | 0.3374    | 0.8300    | 0.8525   |
| 26    | 0.3384    | 0.3133    | 0.8550    | 0.8675   |
| **34** | **0.3079** | **0.2777** | **0.8710** | **0.8800** |

### Observations
- Model shows consistent improvement from epoch 3 to epoch 34
- Training accuracy increased from 61% to 87.1%
- Testing accuracy increased from 69% to 88%
- Early stopping mechanism prevents overfitting

## 🚀 Usage

### 1. Install Dependencies
```bash
pip install torch torchvision numpy matplotlib tqdm jcopdl
```

### 2. Dataset Preparation
Ensure the dataset is available in the appropriate folder structure in the `data/` directory

### 3. Training the Model
Open and run the `pest-detection_with_cnn.ipynb` notebook sequentially:
- Import libraries
- Setup dataset & dataloader
- Define model architecture
- Training loop
- Evaluate results

### 4. Inference
Use the trained model to predict new images:
```python
model.eval()
with torch.no_grad():
    output = model(new_image)
    prediction = output.argmax(1)
    # 0: invasive, 1: noninvasive
```

## 📦 Dependencies

- **Python 3.x**
- **PyTorch** - Deep learning framework
- **torchvision** - Dataset & image transformations
- **NumPy** - Numerical operations
- **Matplotlib** - Visualization
- **tqdm** - Progress bar
- **jcopdl** - Custom layers & callbacks

## 📝 Notes

- Model uses CUDA for GPU acceleration if available
- Data augmentation significantly helps improve model performance
- Early stopping is implemented to prevent overfitting
- Model is saved in the `model/` directory after training

## 👨‍💻 Author

Created as part of Deep Learning education with a focus on Convolutional Neural Networks.

## 📄 License

This project is created for educational and research purposes.

---

**Note**: Make sure to adjust the dataset path according to your data location before running the notebook.
