::: {align="center"}
# Credit Score Classification Using Artificial Neural Networks

**A multi-class classification project using a feed-forward neural
network to predict customer credit-score categories.**

`<br>`{=html}

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Preprocessing-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
:::

------------------------------------------------------------------------

## Project Overview

This project explores the use of an **Artificial Neural Network (ANN)**
to classify customer records into one of three credit-score categories:
**Poor, Standard, or Good**.

Implemented in Python with TensorFlow/Keras, the notebook follows a
practical supervised-learning workflow: loading and inspecting a
dataset, encoding selected categorical variables, preparing training and
test sets, standardizing features, building a Multi-Layer Perceptron
(MLP), training the network, and evaluating its predictions.

The project is intended as an applied demonstration of a neural-network
classification pipeline. It is an educational modelling exercise, not a
credit-decision system and not a substitute for a professionally
validated financial-risk model.

## At a Glance

  Item                     Description
  ------------------------ ----------------------------------------------
  Problem type             Supervised, multi-class classification
  Prediction target        `Credit_Score`
  Target classes           Poor, Standard, Good
  Model                    Feed-forward Artificial Neural Network (MLP)
  Framework                TensorFlow / Keras
  Data preparation         One-hot encoding and standardization
  Evaluation in notebook   Test-set accuracy and training curves
  Main artifact            Jupyter Notebook

## Objectives

-   Explore the structure and class distribution of a credit-score
    dataset.
-   Convert selected categorical predictors into numerical features.
-   Encode the target classes for model training.
-   Split the observations into training and test subsets.
-   Standardize the input features without fitting the scaler on test
    data.
-   Build and train a multi-class neural-network classifier.
-   Evaluate predictions and inspect training and validation behaviour.

## Dataset

The notebook uses the **Processed Data Credit Score** dataset published
on Kaggle:

**Dataset:** [Processed Data Credit Score ---
Kaggle](https://www.kaggle.com/datasets/sudhanshu2198/processed-data-credit-score)

The notebook expects a CSV file named `Score.csv` containing a target
column named `Credit_Score`.

### Target encoding

The notebook maps the target labels to integer class identifiers:

  Credit-score category     Encoded label
  ----------------------- ---------------
  Poor                                  0
  Standard                              1
  Good                                  2

> **Data and usage note:** Review the dataset page and its terms before
> redistributing the data. This repository documents the notebook; it
> does not include a copy of the dataset.

## Workflow

### 1. Load and inspect the data

The notebook loads the CSV into a Pandas DataFrame and inspects:

-   Dataset dimensions and sample records.
-   Column data types and non-null counts.
-   Duplicate-row count.
-   Distribution of the `Credit_Score` target.

### 2. Preprocess features and encode labels

The notebook applies `pandas.get_dummies()` to the following categorical
columns:

-   `Payment_of_Min_Amount`
-   `Credit_Mix`
-   `Payment_Behaviour`

The target column is then mapped to integer labels (`Poor = 0`,
`Standard = 1`, `Good = 2`) so it can be used with sparse categorical
cross-entropy.

### 3. Split and standardize the data

The feature matrix (`X`) is created by dropping `Credit_Score`; the
target vector (`y`) contains that column.

The notebook uses `train_test_split()` with:

  Parameter           Value
  ------------------- -------
  Test set size       20%
  Training set size   80%
  `random_state`      `1`

`StandardScaler` is fitted on the training features and then applied to
both the training and test features. This keeps the test set out of the
scaler-fitting step.

### 4. Build the neural network

The model is a Keras `Sequential` network. Its hidden layers use ReLU
activation, while the output layer uses Softmax to produce a probability
distribution over the three classes.

  Layer                                                    Units Activation
  ---------------- --------------------------------------------- ------------
  Input              Determined by the number of scaled features ---
  Hidden layer 1                                             128 ReLU
  Hidden layer 2                                              32 ReLU
  Output                                                       3 Softmax

**Compilation configuration**

  Setting     Notebook configuration
  ----------- ----------------------------------
  Optimizer   Adam
  Loss        Sparse categorical cross-entropy
  Metric      Accuracy

### 5. Train the model

The notebook trains the model using the scaled training features and
integer-encoded labels.

  Training parameter                        Value
  -------------------- --------------------------
  Epochs                                       50
  Batch size                                   64
  Validation split       20% of the training data

The training history is retained so that training and validation
accuracy and loss can be plotted.

### 6. Generate predictions and evaluate

The model generates class probabilities for the scaled test features.
The predicted class is selected using `argmax` across the output
probabilities.

The notebook calculates **test-set accuracy** with `accuracy_score` and
plots:

-   Training accuracy against validation accuracy.
-   Training loss against validation loss.

It also demonstrates prediction for an individual test observation.

## Model Evaluation

The notebook currently reports test-set accuracy and visualizes the
training history. The numerical accuracy depends on the dataset version
and execution environment, so it is intentionally not stated here as a
fixed result.

After running the notebook, record the observed test accuracy in this
section. For a more complete evaluation, consider adding a confusion
matrix and a classification report with per-class precision, recall, and
F1-score. These are useful for understanding performance across all
three categories rather than relying on accuracy alone.

## Repository Structure

``` text
credit-score-classification-ann/
│
├── Multi_Score_Credit_Score_Classification_Using_ann.ipynb
├── README.md
└── requirements.txt          # Optional: add a pinned environment file
```

## Getting Started

### Prerequisites

-   Python 3.x
-   Jupyter Notebook or JupyterLab
-   Access to the Kaggle dataset

### 1. Clone the repository

Replace `YOUR_USERNAME` with your GitHub username:

``` bash
git clone https://github.com/YOUR_USERNAME/credit-score-classification-ann.git
cd credit-score-classification-ann
```

### 2. Install the dependencies

The notebook uses the following Python packages:

``` bash
pip install numpy pandas matplotlib scikit-learn tensorflow kagglehub jupyter
```

For a more reproducible setup, consider creating a `requirements.txt`
file with package versions from the environment in which the notebook
was successfully run.

### 3. Obtain the dataset

The notebook includes a KaggleHub download step for the dataset. Ensure
that your Kaggle environment or local KaggleHub setup has the access and
credentials required by Kaggle.

**Important:** The current notebook also reads `Score.csv` from a
Kaggle-specific `/kaggle/input/...` path. That path is specific to
Kaggle notebook environments and may not exist when running locally. If
you run the project outside Kaggle, update the CSV-loading cell to use
the actual path returned by `kagglehub.dataset_download()` (or the
location where you saved `Score.csv`).

### 4. Launch the notebook

``` bash
jupyter notebook
```

Open `Multi_Score_Credit_Score_Classification_Using_ann.ipynb` and run
the cells in order after configuring the dataset path.

## Tools and Libraries

  -----------------------------------------------------------------------
  Library                             Role in this project
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  NumPy                               Numerical operations

  Pandas                              Data loading and tabular data
                                      processing

  Matplotlib                          Training and validation plots

  Scikit-learn                        Train-test split, feature scaling,
                                      accuracy calculation

  TensorFlow / Keras                  Neural-network construction,
                                      training, and prediction

  KaggleHub                           Dataset retrieval
  -----------------------------------------------------------------------

## Possible Next Steps

The following are potential extensions; they are **not currently
implemented** in the notebook:

-   Add a confusion matrix to inspect class-level prediction errors.
-   Report precision, recall, and F1-score for each class.
-   Use a stratified train-test split to preserve class proportions.
-   Set and document random seeds for reproducible training.
-   Compare the ANN with baseline models such as logistic regression or
    tree-based classifiers.
-   Save the trained model and preprocessing scaler for reuse.
-   Add learning-rate scheduling, early stopping, or other
    regularization strategies if justified by validation results.
-   Tune the network architecture and hyperparameters using a controlled
    validation procedure.

## Limitations and Responsible Use

-   Model performance depends on the dataset, its quality, and the way
    it represents customers.
-   Accuracy alone does not show whether performance is balanced across
    the three classes.
-   The notebook does not establish that the model is fair, calibrated,
    robust, or suitable for real-world lending decisions.
-   Financial decisions can materially affect people. Any real-world use
    would require extensive validation, governance, bias assessment,
    explainability, privacy safeguards, and compliance review.

## Author

**YOUR NAME**

[GitHub Profile](https://github.com/YOUR_USERNAME)

------------------------------------------------------------------------

::: {align="center"}
*Built as a hands-on exploration of neural-network-based
classification.*
:::
