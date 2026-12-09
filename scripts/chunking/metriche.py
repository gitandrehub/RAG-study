"""Metriche di qualità dei chunk. Lavorano sugli offset dei chunk
e sulle unità di `segmenta`, così le stesse definizioni valgono per ogni tecnica."""

import re
from collections import Counter

import numpy as np

from chunking.frasi import segmenta
from chunking.tipi import Chunk, Documento

_TAG_IMMAGINE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_PAROLE_MIN_FRASE_RIPETUTA = 5  # sotto, frasi come "Grazie." sarebbero rumore


def _normalizza(testo: str) -> str:
    return " ".join(testo.lower().split())


def unita_nel_chunk(unita: list[tuple[int, int]], c: Chunk) -> list[tuple[int, int]]:
    """Unità interamente contenute nel chunk (quelle tagliate non contano)."""
    return [(a, b) for a, b in unita if c.inizio <= a and b <= c.fine]


def frasi_interrotte(doc: Documento, chunks: list[Chunk]) -> dict:
    """Confini di chunk che cadono strettamente dentro un'unità."""
    unita = segmenta(doc.testo)
    inizi = np.array([a for a, _ in unita])
    fini = np.array([b for _, b in unita])

    def unita_tagliata(p: int) -> int | None:
        dentro = np.flatnonzero((inizi < p) & (p < fini))
        return int(dentro[0]) if len(dentro) else None

    con_confine, tagliate = 0, set()
    for c in chunks:
        colpite = {u for u in (unita_tagliata(c.inizio), unita_tagliata(c.fine)) if u is not None}
        con_confine += bool(colpite)
        tagliate |= colpite
    return {"n_chunk": len(chunks), "chunk_con_confine_interrotto": con_confine,
            "unita_tagliate": len(tagliate)}


def duplicati(docs: list[Documento], chunks: list[Chunk]) -> dict:
    """Chunk identici, caratteri coperti da più chunk, frasi ripetute tra chunk.

    La ridondanza si conta in caratteri e non in token per non legare la
    metrica a un tokenizer: per il fixed è vicina all'overlap del 10%."""
    testi = Counter(_normalizza(c.testo) for c in chunks)
    identici = sum(n - 1 for t, n in testi.items() if t and n > 1)

    per_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        per_doc.setdefault(c.doc, []).append(c)

    totale_car = sum(c.fine - c.inizio for c in chunks)
    coperti = 0
    frasi: Counter[str] = Counter()
    for d in docs:
        cs = per_doc.get(d.percorso, [])
        maschera = np.zeros(len(d.testo), dtype=bool)
        for c in cs:
            maschera[c.inizio : c.fine] = True
        coperti += int(maschera.sum())
        unita = segmenta(d.testo) if cs else []
        for c in cs:
            for a, b in unita_nel_chunk(unita, c):
                f = _normalizza(d.testo[a:b])
                if len(f.split()) >= _PAROLE_MIN_FRASE_RIPETUTA:
                    frasi[f] += 1
    occorrenze = sum(frasi.values())
    return {
        "chunk_identici": identici,
        "pct_caratteri_ridondanti": 100 * (totale_car - coperti) / totale_car if totale_car else 0.0,
        "pct_frasi_ripetute": 100 * (occorrenze - len(frasi)) / occorrenze if occorrenze else 0.0,
    }


def vuoti(chunks: list[Chunk]) -> dict:
    """`vuoti`: solo spazi. `senza_contenuto` (li comprende): nessun carattere
    alfanumerico dopo aver tolto i tag immagine e i simboli markdown."""
    n_vuoti = sum(not c.testo.strip() for c in chunks)
    senza = sum(not any(ch.isalnum() for ch in _TAG_IMMAGINE.sub("", c.testo)) for c in chunks)
    return {"vuoti": n_vuoti, "senza_contenuto": senza}


def distribuzione_token(n_token: list[int]) -> dict:
    chiavi = ["min", "p5", "p25", "mediana", "p75", "p95", "max", "media", "dev_std"]
    if not n_token:
        return dict.fromkeys(chiavi)
    x = np.asarray(n_token, dtype=float)
    p = np.percentile(x, [5, 25, 50, 75, 95])
    valori = [x.min(), *p[:2], p[2], *p[3:], x.max(), x.mean(), x.std()]
    return {k: float(v) for k, v in zip(chiavi, valori)}


def coerenza(emb_frasi: np.ndarray) -> float | None:
    """Media del coseno su tutte le coppie di frasi (righe già normalizzate)."""
    if len(emb_frasi) < 2:
        return None
    n = len(emb_frasi)
    sim = emb_frasi @ emb_frasi.T
    # Somma del triangolo superiore senza ciclare sulle coppie (chunk semantic grandi).
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))
