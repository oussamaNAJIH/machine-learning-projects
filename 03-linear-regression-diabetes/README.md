# Predicting Diabetes Progression with Linear Regression

A multiple linear regression model built **from scratch with NumPy** (model, cost function, gradient and gradient descent), trained on the Diabetes dataset from scikit-learn: predict how much a patient's diabetes progresses in one year from 10 medical measurements.

This project was done solo, following the [linear regression checklist](../01-linear-regression-california-housing/CHECKLIST.md).

## What the notebook covers

1. Loading the data and understanding the 10 medical features
2. Exploring: target histogram, feature histograms, ranges, correlations with the target, a correlation heatmap between the features, scatter plots
3. Train/test split and z-score normalization (using training statistics only)
4. Implementing the model, cost function, gradient and gradient descent
5. Choosing the learning rate (α = 0.001 → 0.5): highly correlated features (`s1` and `s2`, 0.90) need a larger α to converge
6. Evaluating on the test set with the cost J, a baseline that always predicts the mean, actual vs predicted, and residuals
7. Checking the results against scikit-learn's `LinearRegression`
8. Testing polynomial features
9. Interpreting the learned weights

## Results

| | Value |
|---|---|
| Best learning rate | α = 0.5 |
| J_train | 1434.3 |
| J_test | 1449.9 |
| Typical error (√(2·J_test)) | ≈ 54 points (baseline: 78) |

- The model explains about **half** of the variation in the progression, with no overfitting.
- The weights match scikit-learn's `LinearRegression` to within 0.41.
- Polynomial features do not help: adding `bmi²` and `s5²` gains about 1 point, and all degree-2 features (65) overfit.
- `s5` (triglycerides), `bmi` and `bp` have the largest positive effects. The cholesterol columns share their effect and must be read together.

## Run it

Open `diabetes_progression_linear_regression.ipynb` in Jupyter or Google Colab and run all cells.

Requirements: `numpy`, `pandas`, `matplotlib`, `scikit-learn`
