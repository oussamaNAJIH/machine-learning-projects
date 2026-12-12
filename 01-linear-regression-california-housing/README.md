# Predicting California House Prices with Linear Regression

A multiple linear regression model built **from scratch with NumPy**: model, cost function, gradient and gradient descent. It's trained on the California Housing dataset from scikit-learn.

## What the notebook covers

1. Loading and exploring the data (summary statistics, histograms, correlations)
2. Cleaning: removing the districts whose value is capped at $500,001
3. Train/test split and z-score normalization (using training statistics only)
4. Implementing the model, cost function, gradient and gradient descent
5. Choosing the learning rate by comparing learning curves (α = 0.001 → 0.1)
6. Evaluating on the test set with the cost function J
7. Checking the results against scikit-learn's `LinearRegression`
8. Testing polynomial features (degrees 1, 2 and 3)
9. Interpreting the learned weights

## Results

| | Value |
|---|---|
| Best learning rate | α = 0.1 |
| J_train | 0.1993 |
| J_test | 0.2066 |
| Typical error (√(2·J_test)) | ≈ $64,000 |

- The weights match scikit-learn's `LinearRegression` to within 0.004.
- Degree-2 polynomial features lower the typical error to about $60,000, while degree 3 overfits (about $76,000 on the test set).
- `MedInc` (median income) has the largest positive effect, and `Latitude`/`Longitude` have large negative effects: prices fall further from the coast.

## Run it

Open `california_linear_regression.ipynb` in Jupyter or Google Colab and run all cells.

Requirements: `numpy`, `pandas`, `matplotlib`, `scikit-learn`

[Checklist used for this project](CHECKLIST.md)
