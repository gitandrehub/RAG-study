"""Semantic chunking: si taglia dove due unità consecutive sono lontane.

La soglia è un percentile delle distanze del documento (non un valore assoluto)
perché i modelli confrontati hanno scale di similarità diverse.
"""

import numpy as np

from chunking.embedder import Embedder
from chunking.frasi import segmenta
from chunking.tipi import Chunk, Documento


def punti_di_taglio(distanze: np.ndarray, percentile: float) -> list[int]:
    """Indici i dove si taglia tra l'unità i e la i+1."""
    if len(distanze) == 0:
        return []
    soglia = np.percentile(distanze, percentile)
    return [int(i) for i in np.flatnonzero(distanze > soglia)]


def chunk_semantic(doc: Documento, embedder: Embedder, percentile: float = 95.0) -> list[Chunk]:
    unita = segmenta(doc.testo)
    if not unita:
        return []
    emb = embedder.encode([doc.testo[a:b] for a, b in unita])
    distanze = 1.0 - np.sum(emb[:-1] * emb[1:], axis=1)
    gruppi, primo = [], 0
    for i in punti_di_taglio(distanze, percentile):
        gruppi.append((primo, i))
        primo = i + 1
    gruppi.append((primo, len(unita) - 1))
    chunks = []
    for k, (p, u) in enumerate(gruppi):
        inizio, fine = unita[p][0], unita[u][1]
        chunks.append(Chunk(doc.percorso, k, inizio, fine, doc.testo[inizio:fine]))
    return chunks
