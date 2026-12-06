"""Classifieurs comparés par le juge (tous avec predict_proba, aucun réglage sur les folds de test)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class Prototypes(BaseEstimator, ClassifierMixin):
    """Plus proche prototype : un vecteur moyen par classe, similarité cosinus, softmax à température fixe."""

    def __init__(self, temperature: float = 0.05):
        self.temperature = temperature

    @staticmethod
    def _norme(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        self.centre_ = X.mean(axis=0)
        Xn = self._norme(X - self.centre_)
        self.classes_ = np.unique(y)
        self.prototypes_ = self._norme(np.stack([Xn[y == c].mean(axis=0) for c in self.classes_]))
        return self

    def predict_proba(self, X):
        s = self._norme(np.asarray(X, dtype=np.float64) - self.centre_) @ self.prototypes_.T / self.temperature
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _logreg(C):
    def fabrique():
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))

    return fabrique


def _lda():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def _knn():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), KNeighborsClassifier(5, metric="cosine", weights="distance"))


def _svm():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.01, probability=True, class_weight="balanced", random_state=0))


def _pca_logreg():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), PCA(0.95, svd_solver="full"), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))


CLASSIFIEURS = {
    "logreg C=1": _logreg(1.0),
    "logreg C=0.01": _logreg(0.01),
    "logreg C=100": _logreg(100.0),
    "acp 95 % + logreg": _pca_logreg,
    "lda retrecie": _lda,
    "svm lineaire C=0.01": _svm,
    "5-ppv cosinus": _knn,
    "prototypes cosinus": Prototypes,
}
