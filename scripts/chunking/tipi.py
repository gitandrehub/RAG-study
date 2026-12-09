"""Tipi condivisi da tutte le tecniche di chunking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Documento:
    """Un .md del corpus. `percorso` è relativo alla radice del corpus, con '/'."""

    percorso: str
    testo: str


@dataclass(frozen=True)
class Chunk:
    """Un pezzo di documento. Gli offset indicizzano il testo originale:
    `documento.testo[inizio:fine] == testo`, così le metriche possono
    ragionare sulle posizioni invece che sul contenuto."""

    doc: str
    indice: int
    inizio: int
    fine: int
    testo: str
