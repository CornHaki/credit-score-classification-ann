<div align="center">

# Credit Score Classification with an Artificial Neural Network

A multi-layer perceptron that classifies credit records as **Poor**, **Standard**, or **Good**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-F7931E?logo=scikitlearn&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-73.5%25-2ea44f)

</div>

---

## Contents

[Overview](#overview) · [Results](#results) · [Dataset](#dataset) · [Pipeline](#pipeline) · [Model](#model) · [Getting Started](#getting-started) · [Limitations](#limitations) · [Roadmap](#roadmap)

## Overview

This project treats credit scoring as a supervised, three-class classification problem. A neural network built with TensorFlow and Keras learns to predict a score category from 26 input features describing a customer's income, debt, repayment behaviour, and credit history.

## Results

| Metric | Value |
|:--|--:|
| **Test accuracy** (19,992 records) | **73.53%** |
| Majority-class reference (always "Standard", full dataset) | 53.17% |
| Final training accuracy / loss | 76.30% / 0.5417 |
| Final validation accuracy / loss | 72.83% / 0.6347 |
| Best validation epoch | 46 of 50 (73.29%, loss 0.6334) |

| Accuracy | Loss |
|:--:|:--:|
| ![Training and validation accuracy][(https://drive.google.com/file/d/1xUs4N6D0ZIsba0XXSo-GouHoygGmKgas/view?usp=sharing)](https://drive.google.com/file/d/1xUs4N6D0ZIsba0XXSo-GouHoygGmKgas/view?usp=sharing) | ![Training and validation loss](assets/loss_curve.png) |

Training accuracy keeps rising while validation accuracy improves more slowly and fluctuates. The gap of about 3.5 points by the final epoch suggests mild overfitting.

> **Note:** see [Limitations](#limitations) before interpreting the test accuracy. The random row-level split may overstate performance on unseen customers.

## Dataset

[Processed Data Credit Score](https://www.kaggle.com/datasets/sudhanshu2198/processed-data-credit-score) from Kaggle (`Score.csv`). It is not included in this repository.

- **Size:** 99,960 rows and 21 columns (20 predictors and 1 target)
- **Quality:** no missing values and no fully duplicated rows
- **Types:** 17 numeric columns and 4 categorical columns, including the target

### Class distribution

| Label | Class | Records | Share |
|:--:|:--|--:|--:|
| 0 | Poor | 28,988 | 29.0% |
| 1 | Standard | 53,149 | 53.2% |
| 2 | Good | 17,823 | 17.8% |

The classes are imbalanced, with "Good" the least represented.

### Features

| Group | Columns |
|:--|:--|
| Profile and income | `Age`, `Annual_Income`, `Monthly_Inhand_Salary`, `Monthly_Balance`, `Amount_invested_monthly` |
| Accounts and loans | `Num_Bank_Accounts`, `Num_Credit_Card`, `Num_of_Loan`, `Interest_Rate`, `Total_EMI_per_month`, `Outstanding_Debt` |
| Credit behaviour | `Credit_History_Age`, `Credit_Utilization_Ratio`, `Credit_Mix`, `Changed_Credit_Limit`, `Num_Credit_Inquiries` |
| Repayment | `Delay_from_due_date`, `Num_of_Delayed_Payment`, `Payment_of_Min_Amount`, `Payment_Behaviour` |

## Pipeline

```mermaid
flowchart LR
    A[Load and inspect] --> B[One-hot encode]
    B --> C[Split 80:20]
    C --> D[Standardize]
    D --> E[Train MLP]
    E --> F[Evaluate]
```

1. **Inspection:** check shape, data types, duplicates, and class counts.
2. **Encoding:** one-hot encode `Payment_of_Min_Amount`, `Credit_Mix`, and `Payment_Behaviour` with `drop_first=True`, giving 26 features. Map the target to 0, 1, and 2.
3. **Splitting:** hold out 20% as a test set (`random_state=1`).
4. **Scaling:** fit `StandardScaler` on the training set only, then apply it to both sets.
5. **Training:** fit the network, using 20% of the training data for validation.
6. **Evaluation:** compute test accuracy, plot learning curves, and inspect a sample prediction.

## Model

| Layer | Output units | Activation | Parameters |
|:--|--:|:--|--:|
| Input | 26 | n/a | 0 |
| Dense | 128 | ReLU | 3,456 |
| Dense | 32 | ReLU | 4,128 |
| Dense (output) | 3 | Softmax | 99 |
| **Total** | | | **7,683** |

| Setting | Value |
|:--|:--|
| Optimizer | Adam |
| Loss | Sparse categorical cross-entropy |
| Epochs | 50 |
| Batch size | 64 |
| Validation split | 0.2 of training data |

### Sample prediction

For the second test record, the network outputs:

| Poor | Standard | Good |
|--:|--:|--:|
| 87.47% | 12.53% | < 0.01% |

The predicted class is **Poor**.

## Getting Started

### Run on Kaggle

The notebook was written for Kaggle. Upload it, attach the dataset linked above, and run all cells. A GPU is not required.

### Run locally

```bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification-ann.git
cd credit-score-classification-ann

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy pandas matplotlib scikit-learn tensorflow kagglehub jupyter
jupyter notebook
```

Download `Score.csv`, then change the path in the `pd.read_csv(...)` cell to its local location. The first cell lists files under `/kaggle/input` and can be trimmed for local use.

### Project structure

```text
credit-score-classification-ann/
├── assets/
│   ├── accuracy_curve.png
│   └── loss_curve.png
├── multi-score-credit-score-classification-using-ann.ipynb
└── README.md
```

## Limitations

- **Possible data leakage:** the sample rows show the same income, salary, and debt values repeated, which suggests several records per customer. A random row split can then place one customer in both training and test sets.
- **Limited evaluation:** only accuracy is reported, so performance on each class is unknown.
- **Reproducibility:** the data split is seeded, but network initialization and training are not. Results will vary between runs.
- **Responsible use:** the model has not been checked for fairness or explainability and is not suitable for real lending decisions.

## Roadmap

- [ ] Split by customer, if customer identity can be recovered
- [ ] Report a confusion matrix and per-class precision, recall, and F1-score
- [ ] Address class imbalance, for example with class weights
- [ ] Add early stopping and regularization
- [ ] Compare against logistic regression and tree-based models
- [ ] Set random seeds and pin dependency versions

## Author

**YOUR NAME** · [GitHub](https://github.com/YOUR_USERNAME)
