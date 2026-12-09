"""Caricamento dei documenti Markdown del corpus."""

from pathlib import Path

from chunking.tipi import Documento


def carica_corpus(radice: Path, pattern: str = "**/*.md") -> list[Documento]:
    """Documenti ordinati per percorso, perché ogni run produca gli stessi chunk
    nello stesso ordine."""
    file = sorted(p for p in radice.glob(pattern) if p.is_file())
    docs = [
        Documento(percorso=p.relative_to(radice).as_posix(), testo=p.read_text(encoding="utf-8"))
        for p in file
    ]
    return sorted(docs, key=lambda d: d.percorso)
