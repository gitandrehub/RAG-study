"""Lettura di un documento intero a finestre (long late chunking, Algoritmo 2
del paper 2409.04701) per modelli con contesto corto come DPR e ColBERT."""

from collections.abc import Callable

import numpy as np

from chunking.late import macro_finestre


def token_a_finestre(
    ids: list[int],
    avanti: Callable[[list[int]], np.ndarray],
    l_max: int,
    n_speciali: int,
    overlap: int,
) -> np.ndarray:
    """Un vettore per ogni token di `ids`. `avanti(finestra)` restituisce un
    vettore per token di contenuto della finestra (token speciali già tolti).
    Ogni finestra ha al più `l_max - n_speciali` token di contenuto e ripete
    `overlap` token della precedente come contesto; di ogni token si tiene il
    vettore della prima finestra in cui è nuovo."""
    contenuto = l_max - n_speciali
    pezzi = []
    for inizio, fine, primo in macro_finestre(len(ids), contenuto + 2, overlap):
        h = avanti(ids[inizio:fine])
        assert len(h) == fine - inizio, (len(h), fine - inizio)
        pezzi.append(h[primo - inizio :])
    return np.concatenate(pezzi) if pezzi else np.zeros((0, 0), dtype=np.float32)


def token_nello_span(offsets: list[tuple[int, int]], inizio: int, fine: int) -> np.ndarray:
    """Maschera dei token interamente contenuti in [inizio, fine)."""
    return np.array([inizio <= a and b <= fine for a, b in offsets], dtype=bool)
