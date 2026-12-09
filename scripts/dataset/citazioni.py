"""Dalla citazione copiata da un agente alle posizioni nel testo originale.

Gli agenti copiano il testo invece di contare i caratteri; qui lo ritroviamo
ignorando le differenze di spazi (Datalab mette "  \n" a fine riga)."""

import re


def trova_citazione(testo: str, citazione: str) -> list[tuple[int, int]]:
    """Tutte le occorrenze (inizio, fine). Più di una vuol dire citazione ambigua:
    decide chi chiama, qui non si sceglie."""
    parole = citazione.split()
    if not parole:
        return []
    # Una sola ricerca tollerante agli spazi: copre anche la corrispondenza esatta
    # e vede tutte le occorrenze, quindi l'ambiguità non sfugge.
    schema = r"\s+".join(re.escape(p) for p in parole)
    return [(m.start(), m.end()) for m in re.finditer(schema, testo)]
