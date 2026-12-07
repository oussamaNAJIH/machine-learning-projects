# Checklist: training a logistic regression model

Use it when the target is a yes/no class (malignant or benign, spam or not). The model predicts a probability f(x) = g(w · x + b), where g is the sigmoid.

Each step matches a step of [`breast_cancer_logistic_regression.ipynb`](breast_cancer_logistic_regression.ipynb). The line under a box is the check that proves the step worked. Put a short Markdown cell above every code cell saying what you do and why.

## Step 1: Load the data

- [ ] Import `numpy`, `pandas`, `matplotlib.pyplot`, the data loader and `train_test_split`; set `np.random.seed(42)`.
- [ ] Load the data into `df`; make the class you want to detect equal to 1 (breast cancer: `malignant = 1 - target`).
- [ ] Show `df.head()`, `df.shape` and `df.info()`; add a table explaining the columns.
      Check: you can state m, n and whether any values are missing (breast cancer: 569 rows, 30 features, no missing values).

## Step 2: Explore the data

- [ ] `df.describe()` and the range (max − min) of each feature: note the very different scales.
- [ ] Baseline accuracy = share of the most frequent class (`value_counts()`). This is the score to beat.
      Check: breast cancer: 357 benign of 569, baseline 62.7%.
- [ ] Correlation of every feature with the target, sorted.
- [ ] For the 2 strongest features: one histogram per class on the same chart (`alpha=0.5`, legend).
- [ ] Choose a pair: feature A = rank 1, feature B = the first feature down the ranking whose correlation with A is below 0.9. Scatter A vs B, one colour per class.
- [ ] After each plot, a Markdown cell that answers its question (balance, strongest features, can a straight line separate the classes?).

## Step 3: Clean the data

- [ ] Check missing values and duplicated rows.
- [ ] Decide what to do with extreme values; keep them when they are real cases the model must learn (breast cancer: kept the largest tumours, mostly malignant).

## Step 4: Split into training and test sets

- [ ] `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`.
- [ ] Convert to NumPy with new names: `X_train_np = X_train.to_numpy()`, … (keep the DataFrames for the column names).
      Check: both sets have about the same share of each class (breast cancer: 455 and 114 rows, about 37% malignant in each).

## Step 5: Scale the features

- [ ] Reuse `zscore_normalize`; fit on the training set only, then `X_test_norm = (X_test_np - mu) / sigma`.
      Check: every column of `X_train_norm` has mean ≈ 0 and standard deviation 1.

## Step 6: The sigmoid function

- [ ] `sigmoid(z) = 1 / (1 + np.exp(-z))`; it works on a number and on an array.
      Check: `sigmoid(0)` is 0.5.

## Step 7: The model

- [ ] `predict_proba(X, w, b)` = `sigmoid(X @ w + b)`. Use `X @ w`, not `w @ X`: X is (m, n) and w is (n,).
- [ ] `predict(X, w, b, threshold=0.5)` = `(prob >= threshold).astype(int)`: compare the probability, not X, and return 0/1, not True/False.
      Check: with w = 0 and b = 0, every probability is 0.5 and every prediction is 1.

## Step 8: The cost function

- [ ] `compute_cost`: J = −(1/m) · [y · log(f) + (1 − y) · log(1 − f)].
- [ ] Clip the probabilities first: `f = np.clip(f, 1e-15, 1 - 1e-15)`. Without it, the cost becomes `nan` when a probability reaches exactly 0 or 1.
      Check: with w = 0 and b = 0, the cost is log(2) ≈ 0.6931.

## Step 9: The gradient

- [ ] `compute_gradient`: `err = predict_proba(X, w, b) - y`, `dj_dw = X.T @ err / m`, `dj_db = np.sum(err) / m`.
      Check: `dj_dw` has one value per feature, and `w` is not changed by the call.

## Step 10: Gradient descent

- [ ] Reuse `gradient_descent` (copy `w_in`, update `w` and `b` together, save the cost, print every 10%).
- [ ] Start from `w = np.zeros(X_train_norm.shape[1])`: the length must match the number of features.
- [ ] Try several learning rates for 1,000 iterations each (breast cancer: 0.001, 0.003, 0.01, 0.03, 0.1); plot all learning curves on one chart.
- [ ] Pick the best alpha, explain why, and train the final model with it.
      Check: the cost goes down every iteration (breast cancer: α = 0.1, cost ≈ 0.07 after 400 iterations).

## Step 11: Evaluate the model

- [ ] Write `confusion_counts` (TP, TN, FP, FN), `accuracy`, `precision` and `recall` yourself.
- [ ] Table of accuracy, precision and recall on train and test, with the baseline.
      Check: the model clearly beats the baseline, and train ≈ test (breast cancer: 98.5% vs 98.2% accuracy).
- [ ] Test confusion matrix as a 2×2 pandas table (breast cancer: TP 40, FN 2, FP 0, TN 72).
- [ ] Precision and recall on the test set for thresholds 0.3, 0.5 and 0.7.
- [ ] Table of the test examples the model got wrong, with their probability and type (FN or FP).
- [ ] Say which error is more dangerous (a missed cancer, FN) and which threshold you would choose.

## Step 12: Draw the decision boundary

- [ ] Select the 2 chosen columns by position: `X_train_norm[:, [20, 27]]` (worst radius, worst concave points).
- [ ] Train a second model on them with `gradient_descent`.
- [ ] Scatter the examples by class and draw the line x₂ = −(w₁x₁ + b) / w₂.
- [ ] Compare the test metrics of the 2-feature and the 30-feature model in one table.
      Check: the line separates most points (breast cancer: 95.6% test accuracy with 2 features vs 98.2% with 30).

## Step 14: Compare with scikit-learn

- [ ] Train `LogisticRegression(C=1.0, max_iter=10000)` on `X_train_norm`, `y_train_np`.
- [ ] Train your own model with the same penalty, λ = 1 (C = 1 / λ): add `(1 / m) * w` to the weight gradient, α = 0.1, 20,000 iterations.
- [ ] Table of your weights and `b` next to `coef_[0]` and `intercept_[0]`.
- [ ] Table of the test accuracy, precision and recall of both models.
      Check: the weights differ by less than about 0.01 and the test results are the same (breast cancer: 96.5% accuracy for both).

## Step 15: Interpret the model

- [ ] Horizontal bar chart of the final model's weights, sorted, one bar per feature name.
- [ ] Explain the largest positive weights: change in log-odds for +1 standard deviation; positive = "malignant" more likely.
- [ ] Point out surprising weights: features that measure the same thing (radius, perimeter, area) share the effect, and some weights are negative even though their correlation is positive.

## Step 16: Conclusion and README

- [ ] Conclusion cell: what you built, test metrics, chosen threshold and why, limits, 2–3 ideas to improve it.
- [ ] README.md: title, summary, dataset source, how to run, results table, the decision boundary chart.
- [ ] Restart & Run All with no errors; every chart has a title, axis labels and a legend where needed.
