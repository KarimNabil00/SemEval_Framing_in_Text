"""TF-IDF + one-vs-rest logistic regression baseline (E1)."""

from __future__ import annotations

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


class TfidfLinearModel:
    def __init__(self, word_ngram=(1, 2), char_ngram=(3, 5), min_df=2,
                 max_features=200_000, sublinear_tf=True, C=4.0,
                 max_iter=2000, class_weight="balanced"):
        self.word = TfidfVectorizer(ngram_range=tuple(word_ngram), min_df=min_df,
                                    max_features=max_features, sublinear_tf=sublinear_tf,
                                    lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=tuple(char_ngram),
                                    min_df=min_df, max_features=max_features,
                                    sublinear_tf=sublinear_tf, lowercase=True)
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight,
                               solver="liblinear"),
            n_jobs=1,
        )

    def _features(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts, y):
        self.clf.fit(self._features(texts, fit=True), (np.asarray(y) > 0.5).astype(int))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return np.asarray(self.clf.predict_proba(self._features(texts)), dtype=np.float64)