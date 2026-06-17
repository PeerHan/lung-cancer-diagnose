# Lung Cancer Prediction with CNNs 🫁

A PyTorch-based CNN for classifying lung CT scans into three categories: **Benign**, **Malignant**, and **Normal**.

This was one of my first deep learning projects using PyTorch, serving as a stepping stone to understand CNNs, training pipelines, and hyperparameter experimentation in a real-world medical imaging context.

---

## Dataset

- **Source:** Iraq-Oncology Teaching Hospital / National Center for Cancer Diseases
- **Size:** 1,097 CT scan images from 110 cases (collected over 3 months in 2019)
- **Classes:** Benign (120), Malignant (561), Normal (416)
- **Split:** 70% Train / 20% Validation / 10% Test
- Images resized from 512×512 to 256×256
- The dataset is a public dataset on [Kaggle](https://www.kaggle.com/datasets/hamdallak/the-iqothnccd-lung-cancer-dataset/data)

> ⚠️ **Note on performance:** The dataset is largely linearly separable, meaning the three classes are visually quite distinct. The high accuracy scores (~100% on validation and test) should therefore not be over-interpreted — this is a relatively easy classification task for a CNN.

---

## Model Architecture

A custom CNN (`CancerCNN`) built from scratch:

```
Feature Extractor:
  Conv2d(3 → 16, kernel=3, no padding) → ReLU → MaxPool(2×2)
  Conv2d(16 → 32, kernel=3, no padding) → ReLU → MaxPool(2×2)

Predictor:
  Linear(500) → LeakyReLU → Linear(3)
```

---

## Training

- **Optimizer:** Adam (lr=0.001)
- **Loss:** CrossEntropyLoss
- **Regularization:** Gaussian noise augmentation (p=0.1), Early Stopping
- **Logging:** TensorBoard
- **41 model variants** were trained and compared across different configurations including dropout, weight decay, SGD, data augmentation (Elastic Transform), and varying network sizes

---

## Results (Best Model)

| Metric | Value |
|---|---|
| Train Accuracy | 99.86% |
| Validation Accuracy | 100% |
| Test Accuracy | 100% |
| Epochs | 15 |
| Training Time | ~9 minutes |

---

## Key Takeaways

- Data augmentation (especially domain-specific techniques like Elastic Transform for CT scans) has a strong impact
- Smaller networks often generalize better and train faster
- Accuracy alone can be misleading — domain knowledge matters
- Early stopping is an effective regularization strategy

---

## Tech Stack

- Python
- PyTorch / TorchVision
- scikit-learn
- Seaborn / Matplotlib
- TensorBoard

---

## Notes

The presentation (`presentation.pdf`) is in German, as this project was submitted for a course at Technische Hochschule Mittelhessen (FB 06 MNI – Bioinformatics).
