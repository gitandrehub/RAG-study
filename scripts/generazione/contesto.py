"""Quali chunk arrivano all'LLM: i primi k del ranking del reranker, filtrati per punteggio."""

from pathlib import Path

from chunking.config import carica_config

RADICE = Path(__file__).resolve().parent.parent.parent


def config() -> dict:
    """config/generazione.toml; `soglia = ""` e `max_token_risposta = ""` diventano None
    (nessun filtro, nessun limite), perché TOML non ha null."""
    cfg = carica_config(RADICE / "config" / "generazione.toml")
    cfg["soglia"] = None if cfg.get("soglia", "") == "" else float(cfg["soglia"])
    cfg["max_token_risposta"] = None if cfg.get("max_token_risposta", "") == "" else int(cfg["max_token_risposta"])
    return cfg


def seleziona(riga: dict, k: int, soglia: float | None) -> list[int]:
    """Id dei primi `k` chunk di una riga di ranking.jsonl con punteggio >= `soglia`,
    nell'ordine del ranking. Una lista vuota vuol dire: niente contesto, niente chiamata."""
    scelti = []
    for c, p in zip(riga["chunk"][:k], riga["punteggi"][:k]):
        if soglia is None or p >= soglia:
            scelti.append(c)
    return scelti
