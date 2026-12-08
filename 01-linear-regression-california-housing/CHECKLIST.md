# Checklist: training a linear regression model

Use it when the target is a number (a price, a temperature, a score). The model predicts f(x) = w · x + b.

Each step matches a step of [`california_linear_regression.ipynb`](california_linear_regression.ipynb). The line under a box is the check that proves the step worked. Each step ends with a code template: change the lines marked `# CHANGE` for your project and keep the rest. Put a short Markdown cell above every code cell saying what you do and why.

## Step 0: Settings

- [ ] Put everything that changes between projects in one cell at the top.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

TARGET    = "MedHouseVal"                     # CHANGE: name of the target column
SEED      = 42                                # same results every run
TEST_SIZE = 0.2                               # 20% of the data for the test set
ALPHAS    = [0.001, 0.003, 0.01, 0.03, 0.1]   # learning rates to compare
NUM_ITERS = 1000                              # iterations of gradient descent

np.random.seed(SEED)
```

## Step 1: Load the data

- [ ] Load the data into a DataFrame `df`; show `df.head()`, `df.shape` and `df.info()`.
- [ ] Add a table explaining each column and its unit, and mark the target.
      Check: you can state m (examples), n (features) and whether any values are missing (California: 20,640 rows, 8 features, no missing values).

```python
# CHANGE: load your own data
from sklearn.datasets import fetch_california_housing
df = fetch_california_housing(as_frame=True).frame
# df = pd.read_csv("my_data.csv")             # for a CSV file

print(df.head())
print(df.shape)                               # (m, number of columns)
df.info()                                     # column types and missing values
```

## Step 2: Explore the data

- [ ] `df.describe()`.
- [ ] Histogram of every column: note the very different ranges, so the features need scaling.
- [ ] Histogram of the target alone: look at its edges for a cap (California: 992 districts at exactly 5.0).
- [ ] Correlation of every feature with the target, sorted.
- [ ] Scatter of the most correlated feature against the target, with `alpha=0.1` (California: `MedInc`, 0.69).
- [ ] Scatter of the chosen pair, coloured by the target (California: `Longitude` vs `Latitude`, the map).
- [ ] After each plot, a Markdown cell that answers its question.

```python
df.describe()

# Histogram of every column
df.hist(figsize=(15, 12), bins=30, edgecolor="black")
plt.tight_layout()
plt.show()

# Histogram of the target
plt.hist(df[TARGET], bins=50, edgecolor="black")
plt.xlabel(TARGET)
plt.ylabel("Number of examples")
plt.title(f"Distribution of {TARGET}")
plt.show()

# Correlation of each feature with the target, strongest first
correlations = df.corr(numeric_only=True)[TARGET].drop(TARGET)
correlations = correlations.sort_values(key=abs, ascending=False)
print(correlations)

# Scatter of the strongest feature against the target
best = correlations.index[0]
plt.scatter(df[best], df[TARGET], alpha=0.1)
plt.xlabel(best)
plt.ylabel(TARGET)
plt.title(f"{best} vs {TARGET}")
plt.show()

# Scatter of a pair of features, coloured by the target
FEATURE_A, FEATURE_B = "Longitude", "Latitude"   # CHANGE: your pair
plt.scatter(df[FEATURE_A], df[FEATURE_B], c=df[TARGET], cmap="viridis", s=5, alpha=0.5)
plt.colorbar(label=TARGET)
plt.xlabel(FEATURE_A)
plt.ylabel(FEATURE_B)
plt.title(f"{TARGET} by {FEATURE_A} and {FEATURE_B}")
plt.show()
```

## Step 3: Clean the data

- [ ] Decide what to do with capped or impossible target values, and explain why (California: removed the 992 capped rows).
- [ ] Look for extreme feature values and decide whether to keep them.
- [ ] Print how many rows were removed.
      Check: no more than about 5% of the rows removed (California: 4.8%).

```python
n_before = len(df)

df = df.dropna()                              # remove rows with missing values
df = df.drop_duplicates()                     # remove duplicated rows
df = df[df[TARGET] < 5.0]                     # CHANGE: your own filter (here: remove capped values)

print(f"Rows removed: {n_before - len(df)} ({(n_before - len(df)) / n_before:.1%})")
```

## Step 4: Split into training and test sets

- [ ] `X` = features, `y` = target; split 80% / 20%.
- [ ] Convert to NumPy with new names, and keep the DataFrames for the column names.
      Check: about 80% / 20% (California: 15,718 and 3,930 rows).

```python
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)

X_train_np, X_test_np = X_train.to_numpy(), X_test.to_numpy()
y_train_np, y_test_np = y_train.to_numpy(), y_test.to_numpy()
print(f"Training set: {X_train_np.shape}, Test set: {X_test_np.shape}")
```

## Step 5: Scale the features

- [ ] Fit the scaling on the training set only, then apply the same `mu` and `sigma` to the test set.
      Check: every column of `X_train_norm` has mean ≈ 0 and standard deviation 1.

```python
def zscore_normalize(X):
    mu = np.mean(X, axis=0)                   # mean of each column
    sigma = np.std(X, axis=0)                 # standard deviation of each column
    return (X - mu) / sigma, mu, sigma

X_train_norm, mu, sigma = zscore_normalize(X_train_np)
X_test_norm = (X_test_np - mu) / sigma        # same mu and sigma: no data leakage

print(X_train_norm.mean(axis=0).round(3), X_train_norm.std(axis=0).round(3))
```

## Step 6: The model

- [ ] `predict(X, w, b)` returns `X @ w + b`.
      Check: with `w = np.zeros(n)` and `b = 1.0`, every prediction is 1.0.

```python
def predict(X, w, b):
    return X @ w + b                          # one prediction per example, shape (m,)
```

## Step 7: The cost function

- [ ] `compute_cost`: J = (1/2m) · Σ (f(x) − y)².
      Check: with w = 0 and b = 0, the cost equals `np.mean(y_train**2) / 2`.

```python
def compute_cost(X, y, w, b):
    m = X.shape[0]
    err = predict(X, w, b) - y
    return np.sum(err ** 2) / (2 * m)

n = X_train_norm.shape[1]
print(compute_cost(X_train_norm, y_train_np, np.zeros(n), 0), np.mean(y_train_np ** 2) / 2)
```

## Step 8: The gradient

- [ ] dJ/dwⱼ = (1/m) · Σ err · xⱼ and dJ/db = (1/m) · Σ err, with `err = predict(X, w, b) - y`.
- [ ] Use NumPy arrays: `X[:, j]` fails on a DataFrame.
      Check: `w` is not changed by the call.

```python
def compute_gradient(X, y, w, b):
    m = X.shape[0]
    err = predict(X, w, b) - y
    dj_dw = (X.T @ err) / m                   # same as a loop: np.sum(err * X[:, j]) / m for each j
    dj_db = np.sum(err) / m
    return dj_dw, dj_db
```

## Step 9: Gradient descent

- [ ] Copy `w_in`, update `w` and `b` at the same time, save the cost in `J_history`, print every 10%.
- [ ] Try several learning rates, from `np.zeros(n)` and `b = 0`, and plot all learning curves on one chart.
- [ ] Pick the best alpha, explain why, and train the final model with it.
      Check: the cost goes down every iteration and flattens (California: α = 0.1, J ≈ 0.1993). If it goes up or becomes `nan`, alpha is too large.

```python
def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w, b = w_in.copy(), b_in                  # copy: the array passed in is not modified
    J_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw                 # update w and b at the same time
        b = b - alpha * dj_db
        J_history.append(compute_cost(X, y, w, b))
        if (i + 1) % max(1, num_iters // 10) == 0:
            print(f"iteration {i + 1}: cost {J_history[-1]:.4f}")
    return w, b, J_history

# Compare the learning rates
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

# Train the final model
BEST_ALPHA = 0.1                              # CHANGE: the best alpha from the plot
w, b, J_history = gradient_descent(X_train_norm, y_train_np, np.zeros(n), 0, BEST_ALPHA, NUM_ITERS)
```

## Step 10: Evaluate the model

- [ ] Compute the cost on both sets and turn it into a typical error: √(2 · J) (California: ≈ 0.64, so about $64,000).
      Check: `J_train` ≈ `J_test`, so no overfitting (California: 0.1993 vs 0.2066).
- [ ] Scatter of actual vs predicted values on the test set, with the line y = x.
- [ ] Histogram of the residuals (actual − predicted).
      Check: the mean residual is ≈ 0.
- [ ] Print a few real values next to their predictions.

```python
J_train = compute_cost(X_train_norm, y_train_np, w, b)
J_test  = compute_cost(X_test_norm, y_test_np, w, b)
print(f"J_train = {J_train:.4f}, J_test = {J_test:.4f}")
print(f"Typical error on the test set ≈ {np.sqrt(2 * J_test):.2f}")   # same unit as the target

y_test_pred = predict(X_test_norm, w, b)

# Actual vs predicted
plt.scatter(y_test_np, y_test_pred, alpha=0.2, s=8)
lims = [y_test_np.min(), y_test_np.max()]
plt.plot(lims, lims, color="red", label="y = x (perfect prediction)")
plt.xlabel("Actual value")
plt.ylabel("Predicted value")
plt.title("Actual vs predicted values (test set)")
plt.legend()
plt.show()

# Residuals
residuals = y_test_np - y_test_pred
plt.hist(residuals, bins=50, edgecolor="black")
plt.axvline(0, color="red", label="no error")
plt.xlabel("Residual (actual - predicted)")
plt.ylabel("Number of examples")
plt.title("Residuals on the test set")
plt.legend()
plt.show()
print(f"Mean residual: {residuals.mean():.4f}")

for i in range(5):
    print(f"Real: {y_test_np[i]:.2f}   Predicted: {y_test_pred[i]:.2f}")
```

## Step 11: Compare with scikit-learn

- [ ] Train `LinearRegression()` on the same data; store its results in new names, not in `w` and `b`.
- [ ] Table: your weights, scikit-learn's and the difference.
      Check: the weights agree to about 0.004 and `b` is the same. If not, train for more iterations.

```python
sk_model = LinearRegression().fit(X_train_norm, y_train_np)

comparison = pd.DataFrame({
    "my model":     w,
    "scikit-learn": sk_model.coef_,
}, index=X.columns)
comparison.loc["b"] = [b, sk_model.intercept_]
comparison["difference"] = comparison["my model"] - comparison["scikit-learn"]
comparison.round(4)
```

## Step 12: Interpret the model

- [ ] Horizontal bar chart of the weights, sorted, negative in red and positive in blue.
- [ ] Explain the largest positive and negative weights: change in prediction for +1 standard deviation of the feature (California: `MedInc` +0.675, `Latitude` −0.805, `Longitude` −0.782).
- [ ] Table of each weight's effect in real units: `w` per standard deviation, `w / sigma` per unit.
- [ ] Note the correlated features, whose weights must be read together (California: Latitude/Longitude, AveRooms/AveBedrms).

```python
weights = pd.Series(w, index=X.columns).sort_values()
plt.barh(weights.index, weights.values, color=["tab:red" if v < 0 else "tab:blue" for v in weights.values])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Weight (effect of +1 standard deviation)")
plt.title("Weights of the model")
plt.show()

UNIT = 100_000                                # CHANGE: value of 1 target unit (California: $100,000)
pd.DataFrame({
    "weight w":         w,
    "effect of +1 std": w * UNIT,
    "effect of +1 unit": w / sigma * UNIT,    # dividing by sigma gives the effect in original units
}, index=X.columns).round(3)
```

## Step 13: Conclusion and README

- [ ] Conclusion cell: what you built, the cleaning, the best alpha, J_train and J_test, the typical error, the scikit-learn check, the key weights and the limits.
- [ ] README.md: title, summary, what the notebook covers, results table, how to run it.
- [ ] Restart & Run All with no errors; every chart has a title, axis labels and a legend where needed.
