"""Lettura e scrittura dei chunk su disco (JSON Lines, una riga per chunk)."""

import json
from pathlib import Path

from chunking.tipi import Chunk


def salva_chunks(percorso: Path, chunks: list[Chunk], n_token: list[int]) -> None:
    percorso.parent.mkdir(parents=True, exist_ok=True)
    with percorso.open("w", encoding="utf-8") as f:
        for c, n in zip(chunks, n_token, strict=True):
            riga = {"doc": c.doc, "indice": c.indice, "inizio": c.inizio, "fine": c.fine,
                    "testo": c.testo, "n_token": n}
            f.write(json.dumps(riga, ensure_ascii=False) + "\n")


def leggi_chunks(percorso: Path) -> tuple[list[Chunk], list[int]]:
    chunks, n_token = [], []
    with percorso.open(encoding="utf-8") as f:
        for riga in f:
            r = json.loads(riga)
            n_token.append(r.pop("n_token"))
            chunks.append(Chunk(**r))
    return chunks, n_token
