"""Metriche di ogni domanda su un ranking e loro aggregazione (totale e per tipo)."""

from retrieval.metriche import failed, hit, media_e_dev, mrr, ndcg
from retrieval.rilevanza import IndiceChunk, rilevanza_domanda

METRICHE = ("hit", "failed", "ndcg", "mrr")
TIPI = ("specifica", "sparsa", "generale_lunga", "generale_breve")


def valuta_domande(domande: list[dict], ranking: dict[str, list[int]], indice: IndiceChunk,
                   k: int, soglia: float = 0.5) -> list[dict]:
    righe = []
    for d in domande:
        per_ev, unione = rilevanza_domanda(d, indice, soglia)
        r = ranking[d["id"]]
        righe.append({"id": d["id"], "tipo": d["tipo"], "n_evidenze": len(per_ev), "n_rilevanti": len(unione),
                      "hit": hit(r, per_ev, k), "failed": failed(r, per_ev, k),
                      "ndcg": ndcg(r, unione, k), "mrr": mrr(r, unione, k)})
    return righe


def _stat(righe: list[dict]) -> dict:
    out: dict = {"n": len(righe)}
    for m in METRICHE:
        out[m] = media_e_dev([r[m] for r in righe])
    return out


def aggrega(righe: list[dict]) -> dict:
    """Media e deviazione standard di popolazione di ogni metrica, sul totale e per tipo."""
    return {"totale": _stat(righe),
            "per_tipo": {t: _stat([r for r in righe if r["tipo"] == t]) for t in TIPI if any(r["tipo"] == t for r in righe)}}
