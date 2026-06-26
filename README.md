# CIFAR-10 Image Classification using Improved CNN

## Project Description

This project implements an Improved Convolutional Neural Network (CNN) using PyTorch to classify images from the CIFAR-10 dataset.

The model uses:
- Data Augmentation
- Batch Normalization
- Dropout
- Adam Optimizer
- Learning Rate Scheduler

These techniques improve the model's performance, increase classification accuracy, and reduce overfitting.

---

## Dataset

**CIFAR-10 Dataset**

- Training Images: **50,000**
- Testing Images: **10,000**
- Number of Classes: **10**

### Classes

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

---

## Model Architecture

### Block 1
- Conv2D (32 Filters)
- Batch Normalization
- ReLU
- Conv2D (32 Filters)
- Batch Normalization
- ReLU
- MaxPooling
- Dropout (0.25)

### Block 2
- Conv2D (64 Filters)
- Batch Normalization
- ReLU
- Conv2D (64 Filters)
- Batch Normalization
- ReLU
- MaxPooling
- Dropout (0.25)

### Block 3
- Conv2D (128 Filters)
- Batch Normalization
- ReLU
- Conv2D (128 Filters)
- Batch Normalization
- ReLU
- MaxPooling
- Dropout (0.30)

### Classifier
- Fully Connected Layer (512 Neurons)
- ReLU
- Dropout (0.50)
- Output Layer (10 Classes)

---

## Training Configuration

- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Learning Rate: 0.001
- Learning Rate Scheduler: StepLR
- Batch Size: 128
- Epochs: 30

---

## Results

- **Test Accuracy:** **87.11%**
- **Dataset:** CIFAR-10
- **Training Epochs:** 30

---

## Project Structure

```
CIFAR10_CNN/
│
├── data/
├── cifar10_85.py
├── requirements.txt
└── README.md
```

---

## Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

---

## Run the Project

Execute the following command:

```bash
python cifar10_85.py
```

---

## Future Improvements

- Train the model using a GPU for faster execution.
- Experiment with deeper CNN architectures such as ResNet or DenseNet.
- Tune hyperparameters to achieve higher accuracy.
- Save and load the trained model using PyTorch model checkpoints.

---

## Author

**Bulbul Chouhan**

Integrated M.Tech in Artificial Intelligence  
VIT Bhopal University