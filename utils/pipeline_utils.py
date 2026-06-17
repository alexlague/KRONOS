import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

class SavgolSmoother(BaseEstimator, TransformerMixin):
    """Wraps scipy's savgol_filter as an sklearn-compatible transformer
    so it can live inside a Pipeline."""

    def __init__(self, window_length=31, polyorder=3):
        self.window_length = window_length
        self.polyorder = polyorder

    def fit(self, X, y=None):
        # Nothing to learn; required for the Pipeline/Estimator API.
        return self

    def transform(self, X):
        return savgol_filter(np.asarray(X), self.window_length, self.polyorder)


def make_lda_labels(y, scale=100_000):
    """Reproduces the original label-construction logic:
    bin the row-wise minimum of y into integer class labels for LDA."""
    y = np.asarray(y)
    return [int(scale * (1.0 - val)) for val in np.min(y, axis=1)]

class CombinedModel(BaseEstimator):
    """
    One object that holds both the feature (X) preprocessing pipeline and
    the target (y) preprocessing pipeline.

    Fit once with `fit(X_train, y_train)`, then use `transform_X` /
    `transform_y` for inference. The whole object pickles cleanly because
    everything inside it (PCA, StandardScaler, LDA, SavgolSmoother) is a
    standard sklearn estimator.
    """

    def __init__(self, n_components_x=10, n_components_y=6,
                 savgol_window=31, savgol_poly=3):
        self.n_components_x = n_components_x
        self.n_components_y = n_components_y
        self.savgol_window = savgol_window
        self.savgol_poly = savgol_poly

    def fit(self, X, y):
        labels = make_lda_labels(y)

        self.x_pipeline_ = Pipeline([
            ('pca', PCA(n_components=self.n_components_x)),
            ('scaler1', StandardScaler()),
            ('lda', LinearDiscriminantAnalysis(n_components=self.n_components_x)),
            ('scaler2', StandardScaler()),
        ])
        # y=labels is passed through to every step's fit_transform; PCA and
        # StandardScaler ignore it, LDA uses it.
        self.x_pipeline_.fit(X, labels)

        self.y_pipeline_ = Pipeline([
            ('smoother', SavgolSmoother(self.savgol_window, self.savgol_poly)),
            ('pca', PCA(n_components=self.n_components_y)),
        ])
        self.y_pipeline_.fit(y)

        # Keep the labels around in case you want to inspect them later.
        self.lda_labels_ = labels
        return self

    def transform_X(self, X):
        """Apply PCA -> StandardScaler -> LDA -> StandardScaler to features."""
        return self.x_pipeline_.transform(X)

    def transform_y(self, y):
        """Apply Savitzky-Golay smoothing -> PCA to targets."""
        return self.y_pipeline_.transform(y)

    def inverse_transform_y(self, y_reduced):
        """Map y back from PCA space to (smoothed) original space."""
        return self.y_pipeline_.named_steps['pca'].inverse_transform(y_reduced)