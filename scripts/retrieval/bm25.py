"""BM25 (solo lessicale) con rank_bm25.

Tokenizzazione: minuscolo, parole alfanumeriche, senza stopword inglesi di
NLTK, con stemming di Porter (lo stesso dei controlli lessicali in scripts/dataset/controlli.py).
"""

import re
from functools import cache

import numpy as np


@cache
def _stopword() -> frozenset[str]:
    from nltk.corpus import stopwords

    return frozenset(stopwords.words("english"))


@cache
def _radice(parola: str) -> str:
    from nltk.stem import PorterStemmer

    return PorterStemmer().stem(parola)


def tokenizza(testo: str) -> list[str]:
    parole = re.findall(r"[^\W_]+", testo.lower())
    return [_radice(p) for p in parole if p not in _stopword()]


class IndiceBM25:
    def __init__(self, testi: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([tokenizza(t) for t in testi], k1=k1, b=b)

    def punteggi(self, query: str) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(tokenizza(query)), dtype=np.float64)
