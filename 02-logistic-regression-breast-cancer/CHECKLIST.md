# Checklist: training a logistic regression model

Use it when the target is a yes/no class (malignant or benign, spam or not). The model predicts a probability f(x) = g(w · x + b), where g is the sigmoid.

Each step matches a step of [`breast_cancer_logistic_regression.ipynb`](breast_cancer_logistic_regression.ipynb). The line under a box is the check that proves the step worked. Each step ends with a code template: change the lines marked `# CHANGE` for your project and keep the rest. Put a short Markdown cell above every code cell saying what you do and why.

## Step 0: Settings

- [ ] Put everything that changes between projects in one cell at the top.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

TARGET     = "malignant"                      # CHANGE: name of the target column (1 = the class to detect)
POSITIVE   = "Malignant"                      # CHANGE: name of class 1, for plots and tables
NEGATIVE   = "Benign"                         # CHANGE: name of class 0
SEED       = 42
TEST_SIZE  = 0.2
ALPHAS     = [0.001, 0.003, 0.01, 0.03, 0.1]  # learning rates to compare
NUM_ITERS  = 1000
THRESHOLDS = [0.3, 0.5, 0.7]                  # thresholds to compare in Step 11

np.random.seed(SEED)
```

## Step 1: Load the data

- [ ] Load the data into `df`; make the class you want to detect equal to 1.
- [ ] Show `df.head()`, `df.shape` and `df.info()`; add a table explaining the columns.
      Check: you can state m, n and whether any values are missing (breast cancer: 569 rows, 30 features, no missing values).

```python
# CHANGE: load your own data
from sklearn.datasets import load_breast_cancer
df = load_breast_cancer(as_frame=True).frame
df[TARGET] = 1 - df["target"]                 # in this dataset 0 = malignant, so flip it
df = df.drop(columns="target")
# df = pd.read_csv("my_data.csv")             # for a CSV file
# df[TARGET] = (df["label"] == "spam").astype(int)   # text labels -> 1 / 0

print(df.head())
print(df.shape)
df.info()
```

## Step 2: Explore the data

- [ ] `df.describe()` and the range (max − min) of each feature: note the very different scales.
- [ ] Count of each class and the baseline accuracy (share of the most frequent class). This is the score to beat.
      Check: breast cancer: 357 benign of 569, baseline 62.7%.
- [ ] Correlation of every feature with the target, sorted.
- [ ] For the 2 strongest features: one histogram per class on the same chart.
- [ ] Choose a pair: feature A = rank 1, feature B = the first feature down the ranking whose correlation with A is below 0.9. Scatter A vs B, one colour per class.
- [ ] After each plot, a Markdown cell that answers its question (balance, strongest features, can a straight line separate the classes?).

```python
df.describe()

# Range of each feature
ranges = (df.max() - df.min()).drop(TARGET).sort_values(ascending=False)
print(ranges.head(5), ranges.tail(5), sep="\n\n")

# Class balance and baseline accuracy
counts = df[TARGET].value_counts()
counts.plot(kind="bar", title="Number of examples per class")
plt.show()
baseline = counts.max() / len(df)
print(f"Baseline accuracy: {baseline:.1%}")

# Correlation of each feature with the target, strongest first
correlations = df.corr(numeric_only=True)[TARGET].drop(TARGET)
correlations = correlations.sort_values(key=abs, ascending=False)
print(correlations)

# One histogram per class for the 2 strongest features
neg, pos = df[df[TARGET] == 0], df[df[TARGET] == 1]
for feature in correlations.index[:2]:
    plt.hist(neg[feature], bins=30, alpha=0.5, label=f"{NEGATIVE} (0)")
    plt.hist(pos[feature], bins=30, alpha=0.5, label=f"{POSITIVE} (1)")
    plt.xlabel(feature)
    plt.ylabel("Number of examples")
    plt.title(f"{feature} by class")
    plt.legend()
    plt.show()

# Choose the pair: A = rank 1, B = first feature with correlation < 0.9 with A
FEATURE_A = correlations.index[0]
FEATURE_B = next(f for f in correlations.index[1:] if abs(df[f].corr(df[FEATURE_A])) < 0.9)
# FEATURE_A, FEATURE_B = "worst radius", "worst concave points"   # CHANGE: or choose them yourself

plt.scatter(neg[FEATURE_A], neg[FEATURE_B], alpha=0.6, label=f"{NEGATIVE} (0)")
plt.scatter(pos[FEATURE_A], pos[FEATURE_B], alpha=0.6, label=f"{POSITIVE} (1)")
plt.xlabel(FEATURE_A)
plt.ylabel(FEATURE_B)
plt.title(f"{FEATURE_A} vs {FEATURE_B}")
plt.legend()
plt.show()
```

## Step 3: Clean the data

- [ ] Check missing values and duplicated rows.
- [ ] Decide what to do with extreme values; keep them when they are real cases the model must learn (breast cancer: kept the largest tumours, mostly malignant).

```python
print(f"Missing values: {df.isna().sum().sum()}, duplicated rows: {df.duplicated().sum()}")

df = df.dropna()
df = df.drop_duplicates()
# df = df[df["some feature"] < 1000]          # CHANGE: only if a value is impossible, not just large
print(df.shape)
```

## Step 4: Split into training and test sets

- [ ] Split 80% / 20% with `stratify=y`, so both sets keep the same share of each class.
- [ ] Convert to NumPy with new names, and keep the DataFrames for the column names.
      Check: both sets have about the same share of each class (breast cancer: 455 and 114 rows, about 37% malignant in each).

```python
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

X_train_np, X_test_np = X_train.to_numpy(), X_test.to_numpy()
y_train_np, y_test_np = y_train.to_numpy(), y_test.to_numpy()
print(f"Training: {X_train_np.shape}, {y_train_np.mean():.1%} class 1")
print(f"Test:     {X_test_np.shape}, {y_test_np.mean():.1%} class 1")
```

## Step 5: Scale the features

- [ ] Fit the scaling on the training set only, then apply the same `mu` and `sigma` to the test set.
      Check: every column of `X_train_norm` has mean ≈ 0 and standard deviation 1.

```python
def zscore_normalize(X):
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    return (X - mu) / sigma, mu, sigma

X_train_norm, mu, sigma = zscore_normalize(X_train_np)
X_test_norm = (X_test_np - mu) / sigma        # same mu and sigma: no data leakage
n = X_train_norm.shape[1]                     # number of features
```

## Step 6: The sigmoid function

- [ ] `sigmoid(z) = 1 / (1 + np.exp(-z))`; it works on a number and on an array.
      Check: `sigmoid(0)` is 0.5.

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-10, 10, 100)
plt.plot(z, sigmoid(z))
plt.xlabel("z")
plt.ylabel("g(z)")
plt.title("The sigmoid function")
plt.show()
```

## Step 7: The model

- [ ] `predict_proba` = `sigmoid(X @ w + b)`. Use `X @ w`, not `w @ X`: X is (m, n) and w is (n,).
- [ ] `predict` compares the probability (not X) with the threshold and returns 0/1, not True/False.
      Check: with w = 0 and b = 0, every probability is 0.5 and every prediction is 1.

```python
def predict_proba(X, w, b):
    return sigmoid(X @ w + b)                 # probability of class 1, shape (m,)

def predict(X, w, b, threshold=0.5):
    return (predict_proba(X, w, b) >= threshold).astype(int)
```

## Step 8: The cost function

- [ ] J = −(1/m) · Σ [y · log(f) + (1 − y) · log(1 − f)].
- [ ] Clip the probabilities first. Without it, the cost becomes `nan` when a probability reaches exactly 0 or 1.
      Check: with w = 0 and b = 0, the cost is log(2) ≈ 0.6931.

```python
def compute_cost(X, y, w, b):
    m = X.shape[0]
    f = np.clip(predict_proba(X, w, b), 1e-15, 1 - 1e-15)   # avoid log(0)
    return -(y @ np.log(f) + (1 - y) @ np.log(1 - f)) / m

print(compute_cost(X_train_norm, y_train_np, np.zeros(n), 0))   # ≈ 0.6931
```

## Step 9: The gradient

- [ ] Same formulas as linear regression, with `err = predict_proba(X, w, b) - y`.
      Check: `dj_dw` has one value per feature, and `w` is not changed by the call.

```python
def compute_gradient(X, y, w, b):
    m = X.shape[0]
    err = predict_proba(X, w, b) - y
    dj_dw = (X.T @ err) / m
    dj_db = np.sum(err) / m
    return dj_dw, dj_db
```

## Step 10: Gradient descent

- [ ] Copy `w_in`, update `w` and `b` together, save the cost, print every 10%.
- [ ] Start from `w = np.zeros(n)`: the length must match the number of features.
- [ ] Try several learning rates and plot all learning curves on one chart.
- [ ] Pick the best alpha, explain why, and train the final model with it.
      Check: the cost goes down every iteration (breast cancer: α = 0.1, cost ≈ 0.07 after 400 iterations).

```python
def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w, b = w_in.copy(), b_in
    J_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        J_history.append(compute_cost(X, y, w, b))
        if (i + 1) % max(1, num_iters // 10) == 0:
            print(f"iteration {i + 1}: cost {J_history[-1]:.4f}")
    return w, b, J_history

histories = {}
for alpha in ALPHAS:
    print(f"--- alpha = {alpha} ---")
    _, _, histories[alpha] = gradient_descent(X_train_norm, y_train_np, np.zeros(n), 0, alpha, NUM_ITERS)

for alpha in ALPHAS:
    plt.plot(histories[alpha], label=f"alpha = {alpha}")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("Learning curves for different learning rates")
plt.legend()
plt.show()

BEST_ALPHA = 0.1                              # CHANGE: the best alpha from the plot
w, b, J_history = gradient_descent(X_train_norm, y_train_np, np.zeros(n), 0, BEST_ALPHA, NUM_ITERS)
```

## Step 11: Evaluate the model

- [ ] Write `confusion_counts`, `accuracy`, `precision` and `recall` yourself.
- [ ] Table of accuracy, precision and recall on train and test, with the baseline.
      Check: the model clearly beats the baseline, and train ≈ test (breast cancer: 98.5% vs 98.2% accuracy).
- [ ] Test confusion matrix as a 2×2 table (breast cancer: TP 40, FN 2, FP 0, TN 72).
- [ ] Precision and recall on the test set for several thresholds.
- [ ] Table of the test examples the model got wrong, with their probability and type (FN or FP).
- [ ] Say which error is more dangerous for your problem and which threshold you would choose.

```python
def confusion_counts(y, y_pred):
    TP = np.sum((y == 1) & (y_pred == 1))     # class 1, predicted 1
    TN = np.sum((y == 0) & (y_pred == 0))     # class 0, predicted 0
    FP = np.sum((y == 0) & (y_pred == 1))     # false alarm
    FN = np.sum((y == 1) & (y_pred == 0))     # missed case
    return TP, TN, FP, FN

def accuracy(y, y_pred):
    TP, TN, FP, FN = confusion_counts(y, y_pred)
    return (TP + TN) / len(y)

def precision(y, y_pred):
    TP, TN, FP, FN = confusion_counts(y, y_pred)
    return TP / (TP + FP) if (TP + FP) > 0 else 0.0

def recall(y, y_pred):
    TP, TN, FP, FN = confusion_counts(y, y_pred)
    return TP / (TP + FN) if (TP + FN) > 0 else 0.0

def metrics_row(y, y_pred):
    return {"accuracy": accuracy(y, y_pred), "precision": precision(y, y_pred), "recall": recall(y, y_pred)}

# Train vs test, with the baseline
y_pred_train = predict(X_train_norm, w, b)
y_pred_test  = predict(X_test_norm, w, b)
results = pd.DataFrame([metrics_row(y_train_np, y_pred_train), metrics_row(y_test_np, y_pred_test)],
                       index=["train", "test"])
results["baseline accuracy"] = baseline
print(results.round(3))

# Confusion matrix of the test set
TP, TN, FP, FN = confusion_counts(y_test_np, y_pred_test)
print(pd.DataFrame([[TP, FN], [FP, TN]],
                   index=[f"Actually {POSITIVE} (1)", f"Actually {NEGATIVE} (0)"],
                   columns=[f"Predicted {POSITIVE} (1)", f"Predicted {NEGATIVE} (0)"]))

# Precision and recall for several thresholds
print(pd.DataFrame([{"threshold": t, **metrics_row(y_test_np, predict(X_test_norm, w, b, t))}
                    for t in THRESHOLDS]).round(3))

# The test examples the model got wrong
prob_test = predict_proba(X_test_norm, w, b)
wrong = y_pred_test != y_test_np
errors = pd.DataFrame({"actual": y_test_np[wrong], "predicted": y_pred_test[wrong],
                       "probability": prob_test[wrong].round(3)}, index=y_test.index[wrong])
errors["type"] = np.where(errors["actual"] == 1, "FN", "FP")
errors
```

## Step 12: Draw the decision boundary

- [ ] Select the 2 chosen columns by position and train a second model on them.
- [ ] Scatter the examples by class and draw the line x₂ = −(w₁x₁ + b) / w₂.
- [ ] Compare the test metrics of the 2-feature and the full model in one table.
      Check: the line separates most points (breast cancer, with `worst radius` + `worst concave points`: 95.6% test accuracy with 2 features vs 98.2% with all 30).

```python
cols = [X.columns.get_loc(FEATURE_A), X.columns.get_loc(FEATURE_B)]   # positions of the 2 features
X_train_2, X_test_2 = X_train_norm[:, cols], X_test_norm[:, cols]

w2, b2, _ = gradient_descent(X_train_2, y_train_np, np.zeros(2), 0, BEST_ALPHA, 3000)

# Boundary: w1*x1 + w2*x2 + b = 0  ->  x2 = -(w1*x1 + b) / w2
x1 = np.linspace(X_train_2[:, 0].min(), X_train_2[:, 0].max(), 100)
x2 = -(w2[0] * x1 + b2) / w2[1]

plt.scatter(X_train_2[y_train_np == 0, 0], X_train_2[y_train_np == 0, 1], alpha=0.6, label=f"{NEGATIVE} (0)")
plt.scatter(X_train_2[y_train_np == 1, 0], X_train_2[y_train_np == 1, 1], alpha=0.6, label=f"{POSITIVE} (1)")
plt.plot(x1, x2, color="black", label="Decision boundary")
plt.xlabel(f"{FEATURE_A} (normalized)")
plt.ylabel(f"{FEATURE_B} (normalized)")
plt.title("Decision boundary of the 2-feature model (training set)")
plt.legend()
plt.show()

pd.DataFrame([metrics_row(y_test_np, y_pred_test), metrics_row(y_test_np, predict(X_test_2, w2, b2))],
             index=["all features", "2 features"]).round(3)
```

## Step 14: Compare with scikit-learn

- [ ] Train `LogisticRegression(C=1.0)`. It regularizes by default, with C = 1 / λ.
- [ ] Train your own model with the same penalty, λ = 1: add `(λ / m) * w` to the weight gradient.
- [ ] Tables: your weights next to scikit-learn's, and the test metrics of both models.
      Check: the weights differ by less than about 0.01 and the test results are the same (breast cancer: 96.5% accuracy for both).

```python
LAMBDA = 1.0                                  # CHANGE: regularization strength
sk_model = LogisticRegression(C=1 / LAMBDA, max_iter=10000).fit(X_train_norm, y_train_np)

# Our model with the same penalty (b is not regularized)
m = X_train_norm.shape[0]
w_reg, b_reg = np.zeros(n), 0
for i in range(20000):
    dj_dw, dj_db = compute_gradient(X_train_norm, y_train_np, w_reg, b_reg)
    w_reg = w_reg - 0.1 * (dj_dw + (LAMBDA / m) * w_reg)
    b_reg = b_reg - 0.1 * dj_db

weights = pd.DataFrame({"my model": w_reg, "scikit-learn": sk_model.coef_[0]}, index=X.columns)
weights.loc["b"] = [b_reg, sk_model.intercept_[0]]
print(weights.round(4))

pd.DataFrame([metrics_row(y_test_np, predict(X_test_norm, w_reg, b_reg)),
              metrics_row(y_test_np, sk_model.predict(X_test_norm))],
             index=["my model", "scikit-learn"]).round(3)
```

## Step 15: Interpret the model

- [ ] Horizontal bar chart of the final model's weights, sorted, one bar per feature name.
- [ ] Explain the largest positive weights: change in log-odds for +1 standard deviation; positive = class 1 more likely.
- [ ] Point out surprising weights: features that measure the same thing share the effect, and some weights are negative even though their correlation is positive.

```python
weights_sorted = pd.Series(w, index=X.columns).sort_values()
plt.figure(figsize=(8, max(4, n * 0.3)))     # taller chart when there are many features
plt.barh(weights_sorted.index, weights_sorted.values)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Weight (change in log-odds per 1 standard deviation)")
plt.title("Weights of the final model")
plt.show()
```

## Step 16: Conclusion and README

- [ ] Conclusion cell: what you built, test metrics, chosen threshold and why, limits, 2–3 ideas to improve it.
- [ ] README.md: title, summary, dataset source, how to run, results table, the decision boundary chart.
- [ ] Restart & Run All with no errors; every chart has a title, axis labels and a legend where needed.
