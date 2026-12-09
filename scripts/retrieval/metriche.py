"""Metriche di retrieval con taglio a k (rilevanza binaria dei chunk).

- hit: quota delle evidenze della domanda che hanno almeno un chunk rilevante
  nei primi k; failed = 1 - hit.
- nDCG@k: DCG = somma di rel_i / log2(i + 1) sui primi k; l'ideale mette in cima
  min(k, numero di chunk rilevanti) chunk rilevanti.
- MRR@k: 1 / posizione del primo chunk rilevante nei primi k, altrimenti 0.

Una domanda senza chunk rilevanti (non trovabile) vale 0 su tutto.
"""

import math
import statistics


def hit(ranking: list[int], rilevanti_per_evidenza: list[set[int]], k: int) -> float:
    primi = set(ranking[:k])
    trovate = sum(1 for r in rilevanti_per_evidenza if r & primi)
    return trovate / len(rilevanti_per_evidenza)


def failed(ranking: list[int], rilevanti_per_evidenza: list[set[int]], k: int) -> float:
    return 1.0 - hit(ranking, rilevanti_per_evidenza, k)


def ndcg(ranking: list[int], rilevanti: set[int], k: int) -> float:
    if not rilevanti:
        return 0.0
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranking[:k]) if c in rilevanti)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(rilevanti))))
    return dcg / idcg


def mrr(ranking: list[int], rilevanti: set[int], k: int) -> float:
    for i, c in enumerate(ranking[:k]):
        if c in rilevanti:
            return 1 / (i + 1)
    return 0.0


def media_e_dev(valori: list[float]) -> tuple[float, float]:
    """Media e deviazione standard di popolazione (sulle domande)."""
    return statistics.fmean(valori), statistics.pstdev(valori)
