"""Forecasting models implemented from scratch (pure Python stdlib).

Two complementary learners, both trained on the same features:
  * RidgeRegression -- closed-form ridge (normal equations + Gaussian
    elimination) on standardised features. Strong, stable, interpretable.
  * GradientBoostingStumps -- histogram gradient boosting over decision
    stumps. Captures non-linear cloud-attenuation effects the linear model
    misses. Feature importances come from total split gain.
The pipeline ensembles them (simple average) and measures everything on a
held-out future time slice.
"""
import math

FEATURE_NAMES = [
    "clear_sky_kw", "clear_x_cloud", "clear_x_cloud2", "cloud_forecast",
    "temp_forecast_c", "humidity_pct", "sin_hour", "cos_hour",
    "sin_doy", "cos_doy", "lag24_kw", "clear_x_temp", "dust_index",
    "clear_sky_kw_sq",
]


def build_features(records):
    """Return (X, y, kept_records) with lag-24h features; first day dropped."""
    X, y, kept = [], [], []
    for i, r in enumerate(records):
        if i < 24:
            continue
        lag24 = records[i - 24]["power_kw"]
        clear = r["clear_sky_kw"]
        cloud = r["cloud_forecast"]
        X.append([
            clear,
            clear * cloud,
            clear * cloud * cloud,
            cloud,
            r["temp_forecast_c"],
            r["humidity_pct"],
            math.sin(math.radians(15.0 * r["hour"])),
            math.cos(math.radians(15.0 * r["hour"])),
            math.sin(math.radians(360.0 * r["day_of_year"] / 365.0)),
            math.cos(math.radians(360.0 * r["day_of_year"] / 365.0)),
            lag24,
            clear * r["temp_forecast_c"] / 100.0,
            r["dust_index"],
            clear * clear,
        ])
        y.append(r["power_kw"])
        kept.append(r)
    return X, y, kept


def _solve_linear_system(A, b):
    """Gaussian elimination with partial pivoting. A: n x n, b: n."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-12:
            raise ValueError("singular matrix")
        M[col], M[pivot] = M[pivot], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


class RidgeRegression:
    """Ridge regression on standardised features (intercept unpenalised)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None
        self.means = None
        self.stds = None
        self.intercept = 0.0

    def fit(self, X, y):
        n, p = len(X), len(X[0])
        self.means = [sum(row[j] for row in X) / n for j in range(p)]
        self.stds = []
        for j in range(p):
            var = sum((row[j] - self.means[j]) ** 2 for row in X) / n
            self.stds.append(math.sqrt(var) or 1.0)
        y_mean = sum(y) / n
        self.intercept = y_mean
        # Normal equations on standardised features.
        A = [[0.0] * p for _ in range(p)]
        b = [0.0] * p
        for row, target in zip(X, y):
            z = [(row[j] - self.means[j]) / self.stds[j] for j in range(p)]
            yc = target - y_mean
            for j in range(p):
                b[j] += z[j] * yc
                zj = z[j]
                Aj = A[j]
                for k in range(j, p):
                    Aj[k] += zj * z[k]
        for j in range(p):
            for k in range(j):
                A[j][k] = A[k][j]
            A[j][j] += self.alpha
        self.weights = _solve_linear_system(A, b)
        return self

    def predict_one(self, row):
        total = self.intercept
        for j, w in enumerate(self.weights):
            total += w * (row[j] - self.means[j]) / self.stds[j]
        return total

    def predict(self, X):
        return [self.predict_one(row) for row in X]

    def coefficients(self):
        return dict(zip(FEATURE_NAMES, self.weights))


class GradientBoostingStumps:
    """Histogram gradient boosting with decision stumps (squared loss).

    Features are binned once (quantile-free uniform bins over the training
    range); each iteration aggregates residuals per bin to find the best
    stump in O(features x samples). Deterministic: no row/feature sampling.
    """

    def __init__(self, n_estimators=160, learning_rate=0.09, n_bins=16,
                 min_leaf=40):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_bins = n_bins
        self.min_leaf = min_leaf
        self.init_ = 0.0
        self.stumps = []          # (feature, threshold, left, right)
        self._edges = []          # per-feature bin edges
        self.importances_ = None

    def _bin_index(self, j, value):
        edges = self._edges[j]
        lo, hi = 0, len(edges)
        while lo < hi:
            mid = (lo + hi) // 2
            if value <= edges[mid]:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def fit(self, X, y):
        n, p = len(X), len(X[0])
        self.init_ = sum(y) / n
        # Uniform bin edges per feature.
        self._edges = []
        for j in range(p):
            col = [row[j] for row in X]
            lo, hi = min(col), max(col)
            if hi == lo:
                self._edges.append([])
            else:
                step = (hi - lo) / self.n_bins
                self._edges.append([lo + step * (k + 1)
                                    for k in range(self.n_bins - 1)])
        # Binned design matrix, feature-major for fast aggregation.
        binned = [[self._bin_index(j, X[i][j]) for i in range(n)]
                  for j in range(p)]
        preds = [self.init_] * n
        gains = [0.0] * p
        self.stumps = []
        for _ in range(self.n_estimators):
            residuals = [y[i] - preds[i] for i in range(n)]
            total = sum(residuals)
            best = None  # (sse_reduction, feature, split_bin, left, right)
            for j in range(p):
                nb = len(self._edges[j]) + 1
                if nb < 2:
                    continue
                sums = [0.0] * nb
                counts = [0] * nb
                bj = binned[j]
                for i in range(n):
                    b = bj[i]
                    sums[b] += residuals[i]
                    counts[b] += 1
                left_sum, left_n = 0.0, 0
                for b in range(nb - 1):
                    left_sum += sums[b]
                    left_n += counts[b]
                    right_n = n - left_n
                    if left_n < self.min_leaf or right_n < self.min_leaf:
                        continue
                    right_sum = total - left_sum
                    gain = (left_sum ** 2 / left_n
                            + right_sum ** 2 / right_n
                            - total ** 2 / n)
                    if best is None or gain > best[0]:
                        best = (gain, j, b, left_sum / left_n,
                                right_sum / right_n)
            if best is None:
                break
            gain, j, split_bin, left_val, right_val = best
            threshold = self._edges[j][split_bin]
            lr = self.learning_rate
            self.stumps.append((j, threshold, lr * left_val, lr * right_val))
            gains[j] += gain
            bj = binned[j]
            for i in range(n):
                preds[i] += lr * (left_val if bj[i] <= split_bin else right_val)
        total_gain = sum(gains) or 1.0
        self.importances_ = {FEATURE_NAMES[j]: gains[j] / total_gain
                             for j in range(p)}
        return self

    def predict_one(self, row):
        total = self.init_
        for j, threshold, left, right in self.stumps:
            total += left if row[j] <= threshold else right
        return total

    def predict(self, X):
        return [self.predict_one(row) for row in X]


class EnsembleForecaster:
    """Average of ridge + boosting, clipped to [0, capacity]."""

    def __init__(self, capacity_kw=5.0, ridge_weight=0.5):
        self.capacity_kw = capacity_kw
        self.ridge_weight = ridge_weight
        self.ridge = RidgeRegression(alpha=1.0)
        self.boosting = GradientBoostingStumps()

    def fit(self, X, y):
        self.ridge.fit(X, y)
        self.boosting.fit(X, y)
        return self

    def predict_one(self, row):
        w = self.ridge_weight
        raw = w * self.ridge.predict_one(row) \
            + (1.0 - w) * self.boosting.predict_one(row)
        return max(0.0, min(self.capacity_kw, raw))

    def predict(self, X):
        return [self.predict_one(row) for row in X]
