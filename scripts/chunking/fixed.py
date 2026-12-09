"""Fixed-size chunking a finestre di token con overlap."""

from chunking.tipi import Chunk, Documento
from chunking.tokenizzatore import Tokenizzatore


def finestre_token(n: int, dimensione: int, overlap: int) -> list[tuple[int, int]]:
    """Intervalli [inizio, fine) di token. Ci si ferma quando una finestra
    arriva all'ultimo token, così non nasce una coda già contenuta nella precedente."""
    if not 0 <= overlap < dimensione:
        raise ValueError("serve 0 <= overlap < dimensione")
    passo = dimensione - overlap
    finestre, inizio = [], 0
    while inizio < n:
        fine = min(inizio + dimensione, n)
        finestre.append((inizio, fine))
        if fine == n:
            break
        inizio += passo
    return finestre


def chunk_fixed(
    doc: Documento, tok: Tokenizzatore, dimensione: int = 500, overlap: int = 50
) -> list[Chunk]:
    offsets = tok.offsets(doc.testo)
    chunks = []
    for i, (a, b) in enumerate(finestre_token(len(offsets), dimensione, overlap)):
        inizio, fine = offsets[a][0], offsets[b - 1][1]
        chunks.append(Chunk(doc.percorso, i, inizio, fine, doc.testo[inizio:fine]))
    return chunks
