# Credit Score Classification Using Artificial Neural Networks

**An end-to-end deep learning project for multi-class credit score prediction.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Neural%20Networks-red?logo=keras&logoColor=white)](https://keras.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

---

## Overview

Credit score classification is a multi-class prediction problem that aims to categorize individuals according to their creditworthiness.

This project develops an **Artificial Neural Network (ANN)** using TensorFlow and Keras to classify customers into three credit score categories: **Poor, Standard, and Good**.

The implementation follows a structured machine learning workflow, beginning with dataset exploration and preprocessing, followed by feature transformation, neural network development, model training, and performance evaluation.

## Problem Statement

Develop a neural network-based classification model that learns patterns from customer financial attributes and predicts the corresponding credit score category.

**Classification Categories**

| Class | Label |
|:--|--:|
| Poor | 0 |
| Standard | 1 |
| Good | 2 |

## Technical Stack

| Technology | Application |
|:--|:--|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Scikit-learn | Data preprocessing and evaluation |
| TensorFlow / Keras | Neural network implementation |
| Jupyter Notebook | Development environment |

## Methodology

### 01 — Data Acquisition & Exploration

- Load the credit score dataset.
- Examine dataset dimensions and feature information.
- Inspect duplicate records.
- Analyze the distribution of target classes.

### 02 — Data Preprocessing

- Apply one-hot encoding to selected categorical features.
- Transform target labels into numerical representations.
- Separate independent variables and the target variable.

### 03 — Dataset Preparation

- Split the dataset into training and testing subsets.
- Apply an 80:20 train-test split.
- Standardize input features using `StandardScaler`.
- Fit the scaler on training data and transform both subsets.

### 04 — Neural Network Architecture

A Sequential Multi-Layer Perceptron (MLP) is implemented using Keras.

| Layer | Units | Activation |
|:--|--:|:--|
| Input | Feature-dependent | — |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output | 3 | Softmax |

**Compilation Configuration**

| Parameter | Configuration |
|:--|:--|
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Evaluation Metric | Accuracy |

### 05 — Model Training

The model is trained using the prepared training dataset with the following configuration:

- Epochs: 50
- Batch size: 64
- Validation split: 20%

### 06 — Model Evaluation

Model predictions are generated using the test dataset.

The notebook evaluates performance through:

- Classification accuracy.
- Training and validation accuracy curves.
- Training and validation loss curves.
- Individual prediction examples.

## Project Structure

```text
credit-score-classification-ann/
│
├── Multi_Score_Credit_Score_Classification_Using_ann.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Kaggle dataset access

### Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification-ann.git
```

Navigate to the project directory:

```bash
cd credit-score-classification-ann
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dataset

The project uses the following Kaggle dataset:

[Processed Data Credit Score — Kaggle](https://www.kaggle.com/datasets/sudhanshu2198/processed-data-credit-score)

Download the dataset and configure the file path in the notebook before execution.

### Execution

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `Multi_Score_Credit_Score_Classification_Using_ann.ipynb` and execute the cells sequentially.

## Results & Visualizations

The notebook generates:

- Training vs. validation accuracy visualization.
- Training vs. validation loss visualization.
- Test-set classification accuracy.
- Sample model predictions.

*Quantitative performance results will be documented after executing the complete notebook.*

## Key Concepts Demonstrated

- Multi-class classification
- Feature engineering and categorical encoding
- Feature standardization
- Artificial Neural Networks
- Multi-Layer Perceptrons
- Model optimization and validation
- Predictive model evaluation

## Author

**YOUR NAME**

[GitHub Profile](https://github.com/YOUR_USERNAME)

---

*Developed as a practical exploration of deep learning techniques for financial data classification.*
