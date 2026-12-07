# Classifying Breast Tumours with Logistic Regression

A logistic regression classifier built **from scratch with NumPy**: sigmoid, model, logistic cost, gradient and gradient descent. It predicts whether a breast tumour is malignant or benign from 30 measurements of its cell nuclei, using the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn.

## What the notebook covers

1. Loading and exploring the data (class balance, baseline accuracy, correlations, histograms by class)
2. Stratified train/test split and z-score normalization (using training statistics only)
3. Implementing the sigmoid, model, cost function, gradient and gradient descent
4. Choosing the learning rate by comparing learning curves (α = 0.001 → 0.1)
5. Evaluating with accuracy, precision, recall and a confusion matrix, and comparing thresholds
6. Drawing the decision boundary of a 2-feature model
7. Checking the results against scikit-learn's `LogisticRegression`
8. Interpreting the learned weights

## Results (test set, 114 tumours)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Baseline (always "benign") | 62.7% | – | 0% |
| 30 features, threshold 0.5 | 98.2% | 100% | 95.2% |
| 30 features, threshold 0.3 | 98.2% | 97.6% | 97.6% |
| 2 features (worst radius, worst concave points) | 95.6% | 97.4% | 90.5% |

- With threshold 0.5 the model makes only 2 mistakes, both missed cancers. Lowering the threshold to 0.3 catches one of them.
- With the same regularization (λ = 1, C = 1), the weights match scikit-learn's `LogisticRegression` to within 0.01.

[Checklist used for this project](CHECKLIST.md)

## Run it

Open `breast_cancer_logistic_regression.ipynb` in Jupyter or Google Colab and run all cells.

Requirements: `numpy`, `pandas`, `matplotlib`, `scikit-learn`
