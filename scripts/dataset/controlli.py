"""Controlli sul dataset prima della revisione umana."""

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


def _parole_di_contenuto(testo: str) -> set[str]:
    """Radici delle parole non stopword: "combine" e "combines" contano uguali."""
    return {_radice(p) for p in re.findall(r"[a-z0-9]+", testo.lower()) if p not in _stopword()}


def sovrapposizione_lessicale(domanda: str, evidenze: list[str]) -> float:
    """Quota delle parole di contenuto della domanda che compaiono nelle evidenze.
    Alta = la domanda copia il testo e favorisce la ricerca per parole chiave."""
    parole = _parole_di_contenuto(domanda)
    if not parole:
        return 0.0
    testo = set().union(*(_parole_di_contenuto(e) for e in evidenze))
    return len(parole & testo) / len(parole)


def quasi_duplicati(emb: np.ndarray, soglia: float = 0.9) -> list[tuple[int, int, float]]:
    """Coppie (i, j, coseno) di domande con embedding (normalizzati) sopra soglia."""
    sim = emb @ emb.T
    i, j = np.triu_indices(len(emb), k=1)
    sopra = sim[i, j] > soglia
    return [(int(a), int(b), float(s)) for a, b, s in zip(i[sopra], j[sopra], sim[i, j][sopra])]


def controlla_sovrapposizione(tipo: str) -> bool:
    """Le domande generali citano per forza il titolo o il nome del concetto,
    quindi per loro la sovrapposizione lessicale non è un difetto."""
    return tipo not in ("generale_lunga", "generale_breve")
