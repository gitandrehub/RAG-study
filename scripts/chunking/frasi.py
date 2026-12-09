"""Segmentazione del markdown in unità (frasi o righe strutturali) con offset.

Le stesse unità servono al semantic chunking, al conteggio delle frasi
interrotte e alla coerenza: per questo restituiamo span sul testo originale
invece di stringhe.
"""

import re
from functools import cache

from nltk.tokenize.punkt import PunktTokenizer

# Righe che nel markdown sono già un'unità a sé: titoli, elenchi, tabelle, immagini.
_RIGA_STRUTTURALE = re.compile(r"\s*(#|[-*+]\s|\d+[.)]\s|\||!\[)")
_SEPARATORE_BLOCCHI = re.compile(r"\n[ \t]*\n")


@cache
def _punkt() -> PunktTokenizer:
    # Il corpus è quasi tutto in inglese (vedi brainstorming del piano 01).
    return PunktTokenizer("english")


def _strip_span(testo: str, a: int, b: int) -> tuple[int, int] | None:
    while a < b and testo[a].isspace():
        a += 1
    while b > a and testo[b - 1].isspace():
        b -= 1
    return (a, b) if b > a else None


def _frasi_di_prosa(testo: str, a: int, b: int) -> list[tuple[int, int]]:
    spans = []
    for x, y in _punkt().span_tokenize(testo[a:b]):
        s = _strip_span(testo, a + x, a + y)
        if s:
            spans.append(s)
    return spans


def _righe(testo: str, a: int, b: int) -> list[tuple[int, int]]:
    righe, inizio = [], a
    for m in re.finditer("\n", testo[a:b]):
        righe.append((inizio, a + m.start()))
        inizio = a + m.end()
    righe.append((inizio, b))
    return righe


def segmenta(testo: str) -> list[tuple[int, int]]:
    """Span (inizio, fine) delle unità, ordinati, senza spazi ai bordi."""
    unita: list[tuple[int, int]] = []
    inizio_blocco = 0
    confini = [(m.start(), m.end()) for m in _SEPARATORE_BLOCCHI.finditer(testo)]
    for fine_blocco, prossimo in [*confini, (len(testo), len(testo))]:
        prosa: tuple[int, int] | None = None  # righe di prosa consecutive da unire
        for a, b in _righe(testo, inizio_blocco, fine_blocco):
            if _RIGA_STRUTTURALE.match(testo, a, b):
                if prosa:
                    unita += _frasi_di_prosa(testo, *prosa)
                    prosa = None
                s = _strip_span(testo, a, b)
                if s:
                    unita.append(s)
            else:
                prosa = (prosa[0], b) if prosa else (a, b)
        if prosa:
            unita += _frasi_di_prosa(testo, *prosa)
        inizio_blocco = prossimo
    return unita
