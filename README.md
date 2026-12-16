# Credit Score Classification Using Artificial Neural Networks

A multi-class classifier, built with TensorFlow and Keras, that assigns customers to **Poor**, **Standard**, or **Good** credit score categories.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-yellow?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model](#model)
- [Getting Started](#getting-started)
- [Results](#results)
- [Limitations](#limitations)
- [Author](#author)

## Overview

This project trains a multi-layer perceptron (MLP) to predict a customer's credit score category from financial attributes. It covers data exploration, preprocessing, model training, and evaluation in a single Jupyter notebook.

| Label | Class |
|:--:|:--|
| 0 | Poor |
| 1 | Standard |
| 2 | Good |

## Dataset

The data comes from [Processed Data Credit Score](https://www.kaggle.com/datasets/sudhanshu2198/processed-data-credit-score) on Kaggle. A Kaggle account is required to download it.

## Methodology

1. **Exploration:** review dataset dimensions, features, duplicate records, and class distribution.
2. **Encoding:** one-hot encode selected categorical features and convert target labels to integers.
3. **Splitting:** divide the data into training (80%) and test (20%) sets.
4. **Scaling:** standardize features with `StandardScaler`, fitted on the training set only to prevent data leakage.
5. **Training:** fit the network, holding out part of the training set for validation.
6. **Evaluation:** measure test accuracy, inspect learning curves, and review sample predictions.

## Model

| Layer | Units | Activation |
|:--|--:|:--|
| Input | Number of features | n/a |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 32 | ReLU |
| Output | 3 | Softmax |

| Setting | Value |
|:--|:--|
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Epochs | 50 |
| Batch size | 64 |
| Validation split | 20% of training data |

## Getting Started

### Prerequisites

- Python 3.x
- Jupyter Notebook
- A Kaggle account

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification-ann.git
cd credit-score-classification-ann
pip install -r requirements.txt
```

### Usage

1. Download the dataset and update the file path in the notebook.
2. Start Jupyter:

   ```bash
   jupyter notebook
   ```

3. Open `Multi_Score_Credit_Score_Classification_Using_ann.ipynb` and run the cells in order.

### Project Structure

```text
credit-score-classification-ann/
├── Multi_Score_Credit_Score_Classification_Using_ann.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Results

The notebook reports test accuracy, plots training and validation accuracy and loss, and shows sample predictions. Quantitative results will be added here after a complete run.

## Limitations

- Accuracy alone can hide weak performance on individual classes. Precision, recall, F1-score, and a confusion matrix would give a fuller picture.
- The model is intended for learning purposes and has not been validated for real lending decisions, which would also require fairness and explainability checks.

## Author

**Dimpal Baishya** · [GitHub](https://github.com/CornHaki)
