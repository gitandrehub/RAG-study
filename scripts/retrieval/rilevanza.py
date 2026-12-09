"""Quali chunk sono rilevanti per una domanda.

Le evidenze del dataset gold sono intervalli di caratteri nei documenti, quindi
la rilevanza si decide per sovrapposizione: un chunk è rilevante per
un'evidenza se ne contiene almeno metà, oppure se almeno metà del chunk è
evidenza. La prima regola copre le evidenze brevi; la seconda le evidenze
lunghe sparse su più chunk e i chunk piccoli. I contatti di bordo non contano.
"""

from collections import defaultdict

from chunking.tipi import Chunk


def sovrapposizione(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def chunk_rilevante(chunk: Chunk, ev: dict, soglia: float = 0.5) -> bool:
    if chunk.doc != ev["doc"]:
        return False
    comune = sovrapposizione(chunk.inizio, chunk.fine, ev["inizio"], ev["fine"])
    if comune == 0:
        return False
    return comune >= soglia * (ev["fine"] - ev["inizio"]) or comune >= soglia * (chunk.fine - chunk.inizio)


class IndiceChunk:
    """Chunk raggruppati per documento. L'id di un chunk è la sua posizione
    nella lista completa, lo stesso id usato nei ranking."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._per_doc: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self._per_doc[c.doc].append(i)

    def rilevanti(self, ev: dict, soglia: float = 0.5) -> set[int]:
        return {i for i in self._per_doc.get(ev["doc"], []) if chunk_rilevante(self.chunks[i], ev, soglia)}


def rilevanza_domanda(domanda: dict, indice: IndiceChunk, soglia: float = 0.5) -> tuple[list[set[int]], set[int]]:
    """Chunk rilevanti per ogni evidenza (in ordine, gruppi appiattiti) e la loro
    unione: un chunk è rilevante per la domanda se lo è per una sua evidenza."""
    per_evidenza = [indice.rilevanti(ev, soglia) for g in domanda["gruppi"] for ev in g]
    unione: set[int] = set().union(*per_evidenza) if per_evidenza else set()
    return per_evidenza, unione
