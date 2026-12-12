# Machine Learning Projects

My machine learning exercises and projects, from linear regression to classification and neural networks.

Most models are first built **from scratch with NumPy** to understand how they work, then compared with libraries such as scikit-learn.

## Projects

| # | Project | Topic | Dataset |
|---|---|---|---|
| 01 | [Predicting California house prices](01-linear-regression-california-housing/) | Multiple linear regression, gradient descent | California Housing |
| 02 | [Classifying breast tumours](02-logistic-regression-breast-cancer/) | Logistic regression, classification metrics, decision boundary | Breast Cancer Wisconsin |
| 03 | [Predicting diabetes progression](03-linear-regression-diabetes/) | Multiple linear regression, baseline, residuals, polynomial features | Diabetes (scikit-learn) |

## Repository structure

Each project has its own folder, numbered in the order it was done. Each folder has a `CHECKLIST.md` with the steps to train that kind of model:

```
machine-learning-projects/
├── 01-linear-regression-california-housing/
│   ├── california_linear_regression.ipynb
│   ├── CHECKLIST.md
│   └── README.md
├── 02-logistic-regression-breast-cancer/
│   ├── breast_cancer_logistic_regression.ipynb
│   ├── CHECKLIST.md
│   └── README.md
├── 03-linear-regression-diabetes/
│   ├── diabetes_progression_linear_regression.ipynb
│   └── README.md
└── ...
```

## Requirements

Python 3 with `numpy`, `pandas`, `matplotlib` and `scikit-learn`. Each notebook can also be opened directly in Google Colab.
