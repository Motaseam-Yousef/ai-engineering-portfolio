# FashionMNIST CNN Classification

## Overview

This project implements a **Convolutional Neural Network (CNN)** with residual connections to classify images from the FashionMNIST dataset into 10 clothing categories. The model is optimized using modern training techniques including data augmentation, learning rate scheduling, and early stopping.

---

## Dataset

* **Dataset**: FashionMNIST

* **Classes (10)**:

  * T-shirt/top, Trouser, Pullover, Dress, Coat
  * Sandal, Shirt, Sneaker, Bag, Ankle boot

* Split:

  * Train: 55,000
  * Validation: 5,000
  * Test: 10,000 

---

## Preprocessing

* Resize images to **32×32**
* Convert to **3-channel grayscale**
* Apply data augmentation (train only):

  * Random horizontal flip
  * Random crop with padding
* Normalize:

  * Mean = (0.5, 0.5, 0.5)
  * Std = (0.5, 0.5, 0.5)

---

## Model Architecture

* Custom CNN with **Residual Blocks**
* Structure:

  * Initial convolution (3 → 64)
  * 3 stages with increasing channels:

    * 64 → 128 → 256
  * Residual connections for feature learning
  * MaxPooling + Dropout for regularization
  * Adaptive Average Pooling
  * Fully connected classifier

---

## Training Setup

* Loss: CrossEntropyLoss (label smoothing = 0.1)
* Optimizer: AdamW

  * Learning rate: 1e-3
  * Weight decay: 1e-4
* Scheduler: OneCycleLR (max_lr = 1e-2)
* Batch size:

  * GPU: 128
* Epochs: up to 50
* Early stopping:

  * Patience = 7 epochs 

---

## Results

* **Best Validation Accuracy**: 95.00%
* **Test Accuracy**: 94.76% 

### Per-Class Accuracy

| Class       | Accuracy |
| ----------- | -------- |
| T-shirt/top | 90.8%    |
| Trouser     | 99.2%    |
| Pullover    | 90.9%    |
| Dress       | 95.9%    |
| Coat        | 93.5%    |
| Sandal      | 99.3%    |
| Shirt       | 83.6%    |
| Sneaker     | 97.4%    |
| Bag         | 99.7%    |
| Ankle boot  | 97.3%    |

---

## Key Features

* Residual CNN architecture
* Data augmentation for generalization
* Label smoothing for stability
* OneCycle learning rate scheduling
* Early stopping to prevent overfitting