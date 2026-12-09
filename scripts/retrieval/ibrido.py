"""Retrieval ibrido: fusione di più ranking con la Reciprocal Rank
Fusion (Cormack, Clarke, Büttcher 2009) o con i punteggi normalizzati (z-score).
Solo calcolo, nessun file."""

from collections import defaultdict

import numpy as np


def rrf(liste: list[list[int]], k_rrf: int = 60, n: int | None = None) -> list[tuple[int, float]]:
    """Ogni chunk prende 1/(k_rrf + posizione), posizione da 1, da ciascuna lista
    in cui compare; i contributi si sommano. Restituisce (id, punteggio) in ordine
    decrescente di punteggio, a parità l'id più basso, al più `n` elementi."""
    punteggi: dict[int, float] = defaultdict(float)
    for lista in liste:
        for posizione, chunk in enumerate(lista, 1):
            punteggi[chunk] += 1 / (k_rrf + posizione)
    ordinati = sorted(punteggi.items(), key=lambda x: (-x[1], x[0]))
    return ordinati if n is None else ordinati[:n]


def zscore(punteggi: list[float]) -> np.ndarray:
    """(punteggio − media) / deviazione standard di popolazione della lista.
    Con punteggi tutti uguali la deviazione è 0 e ogni valore vale 0."""
    p = np.asarray(punteggi, dtype=float)
    dev = p.std()
    return np.zeros_like(p) if dev == 0 else (p - p.mean()) / dev


def fondi_score(liste: list[tuple[list[int], list[float]]], modo: str) -> list[tuple[int, float]]:
    """Fonde liste (chunk, punteggi) dopo aver portato i punteggi di ciascuna a z-score.

    - modo "max": un chunk in più liste prende il valore più alto (piano 05, task 5);
    - modo "somma": i valori delle liste si sommano, con pesi uguali; un chunk assente
      da una lista prende da quella il suo valore più basso, cioè quello dell'ultimo
      chunk salvato (piano 05, task 6).

    Restituisce (id, punteggio) in ordine decrescente, a parità l'id più basso."""
    if modo not in ("max", "somma"):
        raise ValueError(f"modo sconosciuto: {modo!r} (attesi 'max' o 'somma')")
    normalizzate = [dict(zip(chunk, zscore(punteggi))) for chunk, punteggi in liste]
    tutti = set().union(*normalizzate)
    if modo == "max":
        valori = {c: max(z[c] for z in normalizzate if c in z) for c in tutti}
    else:
        minimi = [min(z.values()) for z in normalizzate]
        valori = {c: sum(z.get(c, m) for z, m in zip(normalizzate, minimi)) for c in tutti}
    return sorted(((c, float(v)) for c, v in valori.items()), key=lambda x: (-x[1], x[0]))
