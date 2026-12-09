"""Similarità coseno tra le risposte dei modelli e quelle di riferimento.

Gli embedder restituiscono vettori di norma 1, quindi il coseno è un prodotto scalare."""

import re

import numpy as np

_CITAZIONE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def pulisci(testo: str) -> str:
    """Toglie le citazioni [n]: il riferimento non le ha, nel confronto sono rumore."""
    return " ".join(_CITAZIONE.sub("", testo).split())


def punteggi(righe: list[dict], riferimenti: dict[str, str], embedder) -> list[dict]:
    """Coseno per domanda; None se il modello si è astenuto, ha dato errore o ha
    scritto solo citazioni (niente da confrontare)."""
    valide = [r for r in righe if not r["astenuto"] and not r["errore"] and pulisci(r["risposta"])]
    coseni: dict[str, float] = {}
    if valide:
        a = embedder.encode([pulisci(r["risposta"]) for r in valide])
        b = embedder.encode([riferimenti[r["id"]] for r in valide])
        coseni = {r["id"]: round(float(x), 6) for r, x in zip(valide, (a * b).sum(axis=1))}
    return [{"id": r["id"], "coseno": coseni.get(r["id"])} for r in righe]


def _blocco(valori: list[float | None]) -> dict:
    risposte = [v for v in valori if v is not None]
    return {
        "n": len(valori),
        "astenuti": len(valori) - len(risposte),
        "score": float(np.mean([v or 0.0 for v in valori])) if valori else None,
        "score_risposte": float(np.mean(risposte)) if risposte else None,
    }


def aggrega(punti: list[dict], tipi: dict[str, str], semi: int = 2000) -> dict:
    """Medie per tipo di domanda e sul totale. score: astensione = 0;
    score_risposte: solo le domande a cui il modello ha risposto. IC 95%
    bootstrap (seme 0) dello score totale."""
    per_tipo: dict[str, list[float | None]] = {}
    for p in punti:
        per_tipo.setdefault(tipi[p["id"]], []).append(p["coseno"])
    risultato = {t: _blocco(v) for t, v in per_tipo.items()}
    tutti = np.array([p["coseno"] or 0.0 for p in punti])
    risultato["totale"] = _blocco([p["coseno"] for p in punti])
    if len(tutti):
        rng = np.random.default_rng(0)
        medie = tutti[rng.integers(0, len(tutti), (semi, len(tutti)))].mean(axis=1)
        risultato["totale"]["ic95"] = [float(np.percentile(medie, 2.5)), float(np.percentile(medie, 97.5))]
    return risultato


def pavimento(riferimenti: list[str], embedder) -> float:
    """Coseno medio tra riferimenti di domande diverse: il valore che si ottiene
    confrontando testi dello stesso corpus che non c'entrano tra loro."""
    e = embedder.encode(riferimenti)
    s = e @ e.T
    n = len(riferimenti)
    return float((s.sum() - np.trace(s)) / (n * (n - 1)))
