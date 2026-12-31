"""scikit-learn style wrapper around the repository's Keras DNN (deep_learning/dnn_model.py)."""
from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONFIG = {"hidden_layers": 3, "neurons": 32, "activation": "relu", "dropout": 0.3, "batch_normalization": True,
          "optimizer": "adam", "learning_rate": 1e-3}


class KerasDNN(ClassifierMixin, BaseEstimator):
    """Three hidden layers of 32 units; early stopping on 20% of the training rows."""

    def __init__(self, epochs=100, batch_size=32, patience=10, seed=0):
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed

    def fit(self, X, y):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        from deep_learning.dnn_model import build_dnn
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        a, b, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=self.seed)
        self.model_ = build_dnn(X.shape[1], 2, CONFIG)
        self.model_.fit(a, ya, validation_data=(b, yb), epochs=self.epochs, batch_size=self.batch_size, verbose=0,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=self.patience,
                                                                    restore_best_weights=True)])
        self.classes_ = np.array([0, 1])
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "model_")

    def predict_proba(self, X):
        p = np.asarray(self.model_(np.asarray(X, dtype="float32"), training=False), dtype=float).ravel()
        return np.column_stack([1 - p, p])


def dnn_factory():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KerasDNN())
