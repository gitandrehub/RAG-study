"""Ordinamento dei chunk per punteggio."""

import numpy as np


def ordina(punteggi: np.ndarray | list[float], n: int) -> list[int]:
    """Id dei primi `n` chunk per punteggio decrescente. A parità di punteggio
    (chunk identici) vince l'id più basso, così il ranking è deterministico."""
    p = np.asarray(punteggi, dtype=np.float64)
    ordine = np.lexsort((np.arange(len(p)), -p))
    return ordine[:n].tolist()
