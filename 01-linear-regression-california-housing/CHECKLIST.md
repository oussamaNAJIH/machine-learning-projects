# Checklist: training a linear regression model

Use it when the target is a number (a price, a temperature, a score). The model predicts f(x) = w · x + b.

Each step matches a step of [`california_linear_regression.ipynb`](california_linear_regression.ipynb). The line under a box is the check that proves the step worked. Put a short Markdown cell above every code cell saying what you do and why.

## Step 1: Load the data

- [ ] Import `numpy`, `pandas`, `matplotlib.pyplot`, the data loader, `train_test_split` and `LinearRegression`.
- [ ] Load the data into a DataFrame `df`; show `df.head()`, `df.shape` and `df.info()`.
- [ ] Add a table explaining each column and its unit, and mark the target.
      Check: you can state m (examples), n (features) and whether any values are missing (California: 20,640 rows, 8 features, no missing values).

## Step 2: Explore the data

- [ ] `df.describe()`.
- [ ] Histogram of every column (`df.hist(bins=30)`): note the very different ranges, so the features need scaling.
- [ ] Histogram of the target alone: look at its right edge for a cap (California: 992 districts at exactly 5.0).
- [ ] Correlation of every feature with the target, sorted.
- [ ] Scatter of the most correlated feature against the target, with `alpha=0.1` (California: `MedInc`, 0.69).
- [ ] Scatter of the chosen pair, coloured by the target (California: `Longitude` vs `Latitude`, the map).
- [ ] After each plot, a Markdown cell that answers its question.

## Step 3: Clean the data

- [ ] Decide what to do with capped or impossible target values, and explain why (California: removed the 992 capped rows).
- [ ] Look for extreme feature values and decide whether to keep them.
- [ ] Print how many rows were removed.
      Check: no more than about 5% of the rows removed (California: 4.8%).

## Step 4: Split into training and test sets

- [ ] `X` = features, `y` = target.
- [ ] `train_test_split(X, y, test_size=0.2, random_state=42)`; print the shapes.
      Check: about 80% / 20% (California: 15,718 and 3,930 rows).

## Step 5: Scale the features

- [ ] Write `zscore_normalize(X)` returning `X_norm, mu, sigma` (`np.mean` and `np.std` with `axis=0`).
- [ ] Convert to NumPy (`X_train_np = X_train.to_numpy()`, …).
- [ ] Fit on the training set only: `X_train_norm, mu, sigma = zscore_normalize(X_train_np)`.
- [ ] Scale the test set with the same values: `X_test_norm = (X_test_np - mu) / sigma`.
      Check: every column of `X_train_norm` has mean ≈ 0 and standard deviation 1.

## Step 6: The model

- [ ] `predict(X, w, b)` returns `np.dot(X, w) + b`.
      Check: with `w = np.zeros(n)` and `b = 1.0`, every prediction is 1.0.

## Step 7: The cost function

- [ ] `compute_cost`: J = (1/2m) · Σ (f(x) − y)².
      Check: with w = 0 and b = 0, the cost equals `np.mean(y_train**2) / 2`.

## Step 8: The gradient

- [ ] `compute_gradient`: `err = predict(X, w, b) - y`, then dJ/dwⱼ = (1/m) · Σ err · X[:, j] for each j, and dJ/db = (1/m) · Σ err.
- [ ] Use NumPy arrays: `X[:, j]` fails on a DataFrame.
      Check: `w` is not changed by the call.

## Step 9: Gradient descent

- [ ] `gradient_descent`: copy `w_in`, update `w` and `b` at the same time, save the cost in `J_history`, print every 10% with `max(1, num_iters // 10)`.
- [ ] Try several learning rates for 1,000 iterations each, from `np.zeros(n)` and `b = 0` (California: 0.001, 0.003, 0.01, 0.03, 0.1).
- [ ] Plot all learning curves on one chart, with a legend and axis labels.
- [ ] Pick the best alpha, explain why, and train the final model with it.
      Check: the cost goes down every iteration and flattens (California: α = 0.1, J ≈ 0.1993). If it goes up or becomes `nan`, alpha is too large.

## Step 10: Evaluate the model

- [ ] Compute the cost on both sets: `J_train` and `J_test`.
- [ ] Turn the cost into a typical error in real units: √(2 · J_test) (California: ≈ 0.64, so about $64,000).
      Check: `J_train` ≈ `J_test`, so no overfitting (California: 0.1993 vs 0.2066).
- [ ] Scatter of actual vs predicted values on the test set, with the line y = x; count negative predictions.
- [ ] Histogram of the residuals (actual − predicted).
      Check: the mean residual is ≈ 0.
- [ ] Target vs prediction for each feature (one small plot per feature).
- [ ] Print a few real values next to their predictions.

## Step 11: Compare with scikit-learn

- [ ] Train `LinearRegression()` on `X_train_norm`, `y_train_np`; store its results in new names (`w_sk`, `b_sk`), not in `w` and `b`.
- [ ] Table: your weights, scikit-learn's and the difference.
      Check: the weights agree to about 0.004 and `b` is the same. If not, train for more iterations.

## Step 12: Interpret the model

- [ ] Horizontal bar chart of the weights, sorted, negative in red and positive in blue.
- [ ] Explain the largest positive and negative weights: change in prediction for +1 standard deviation of the feature (California: `MedInc` +0.675, `Latitude` −0.805, `Longitude` −0.782).
- [ ] Table of each weight's effect in real units: `w * 100_000` per standard deviation, `w / sigma * 100_000` per unit.
- [ ] Note the correlated features, whose weights must be read together (California: Latitude/Longitude, AveRooms/AveBedrms).

## Step 13: Conclusion and README

- [ ] Conclusion cell: what you built, the cleaning, the best alpha, J_train and J_test, the typical error, the scikit-learn check, the key weights and the limits.
- [ ] README.md: title, summary, what the notebook covers, results table, how to run it.
- [ ] Restart & Run All with no errors; every chart has a title, axis labels and a legend where needed.
