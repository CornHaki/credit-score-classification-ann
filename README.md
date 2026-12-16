# Credit Score Classification Using Artificial Neural Networks (ANN)

## Project Overview

This project focuses on predicting customer credit scores using an Artificial Neural Network (ANN) built with TensorFlow and Keras.

The model performs a **multi-class classification task**, categorizing customers into three credit score groups:

- Poor
- Standard
- Good

The project demonstrates an end-to-end machine learning workflow, including data inspection, feature preprocessing, categorical encoding, feature scaling, model development, training, evaluation, and prediction.

## Objectives

- Explore and understand the credit score dataset.
- Perform data preprocessing and feature encoding.
- Prepare training and testing datasets.
- Standardize input features using StandardScaler.
- Build and train an Artificial Neural Network.
- Evaluate model performance using classification accuracy.
- Visualize training and validation performance.

## Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow
- Keras
- Jupyter Notebook

## Dataset

The project uses the processed credit score dataset available on Kaggle.

**Dataset:** [Processed Data Credit Score](https://www.kaggle.com/datasets/sudhanshu2198/processed-data-credit-score)

The dataset contains customer financial information and a target variable named `Credit_Score`.

The target classes are encoded as follows:

| Credit Score | Encoded Value |
|---|---:|
| Poor | 0 |
| Standard | 1 |
| Good | 2 |

## Project Workflow

### 1. Data Loading and Exploration
- Load the credit score dataset.
- Inspect dataset dimensions and data types.
- Check for duplicate records.
- Explore the distribution of credit score categories.

### 2. Data Preprocessing
- Apply one-hot encoding to categorical features.
- Encode the target variable into numerical labels.
- Prepare the dataset for neural network training.

### 3. Train-Test Split
- Separate independent features and the target variable.
- Split the dataset into training and testing sets.
- Use an 80:20 train-test split.

### 4. Feature Scaling
- Apply StandardScaler to standardize numerical input features.
- Fit the scaler on training data and transform both training and testing data.

### 5. ANN Model Architecture

The project uses a Sequential Neural Network architecture.

| Layer | Configuration |
|---|---|
| Input Layer | Number of input features |
| Hidden Layer 1 | 128 neurons, ReLU |
| Hidden Layer 2 | 32 neurons, ReLU |
| Output Layer | 3 neurons, Softmax |

**Model Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Epochs: 50
- Batch Size: 64

### 6. Model Training
The neural network is trained using the training dataset with a validation split of 20%.

### 7. Model Evaluation
- Generate predictions on the test dataset.
- Convert predicted probabilities into class labels.
- Calculate classification accuracy.
- Visualize training and validation accuracy.
- Visualize training and validation loss.

## Repository Structure

```text
credit-score-classification-ann/
│
├── Multi_Score_Credit_Score_Classification_Using_ann.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification-ann.git
```

### 2. Navigate to the Project Directory

```bash
cd credit-score-classification-ann
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook

Open Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

`Multi_Score_Credit_Score_Classification_Using_ann.ipynb`

Download the dataset from Kaggle and update the dataset file path in the notebook according to your local environment.

## Results & Visualization

The notebook includes:

- Training vs. Validation Accuracy Curve
- Training vs. Validation Loss Curve
- Test-set classification accuracy
- Example credit score predictions

*Note: Actual performance metrics should be added after running the notebook successfully.*

## Learning Outcomes

Through this project, I explored:

- Multi-class classification using neural networks.
- Categorical feature encoding.
- Feature standardization.
- ANN architecture design.
- Model training and validation.
- Model performance evaluation.
- Prediction using TensorFlow/Keras.

## Author

**Dimpal Baishya**

GitHub: [Your GitHub Profile](https://github.com/CornHaki)

---

If you find this project useful, feel free to star the repository!
