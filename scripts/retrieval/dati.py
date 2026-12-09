"""Lettura di config, domande e chunk per il retrieval."""

import json
from dataclasses import replace
from pathlib import Path

from chunking.archivio import leggi_chunks
from chunking.config import carica_config
from chunking.contestuale import leggi_contesti, testo_contestuale
from chunking.tipi import Chunk

RADICE = Path(__file__).resolve().parent.parent.parent


def config() -> dict:
    return carica_config(RADICE / "config" / "retrieval.toml")


def domande(cfg: dict) -> list[dict]:
    righe = (RADICE / cfg["ingressi"]["domande"]).read_text(encoding="utf-8").splitlines()
    return [json.loads(r) for r in righe if r.strip()]


def contestuale(cfg: dict, tecnica: str) -> dict | None:
    """Sezione di config di una tecnica contestuale (contextual, contextual_400, ...),
    con `base` e `contesti`; None per le altre tecniche."""
    if not tecnica.startswith("contextual"):
        return None
    if tecnica not in cfg:
        raise KeyError(f"manca la sezione [{tecnica}] in config/retrieval.toml (base e contesti)")
    return cfg[tecnica]


def _sorgente(cfg: dict, tecnica: str) -> str:
    """Cartella dei chunk: late usa quelli del fixed, le tecniche contestuali quelli della loro base."""
    if tecnica == "late":
        return cfg["chunking"]["testo_late"]
    sez = contestuale(cfg, tecnica)
    return sez["base"] if sez else tecnica


def file_ingresso(cfg: dict, tecnica: str) -> list[Path]:
    """File da cui si leggono i chunk di una tecnica."""
    file = [RADICE / cfg["ingressi"]["chunking"] / _sorgente(cfg, tecnica) / "chunks.jsonl"]
    sez = contestuale(cfg, tecnica)
    if sez:
        file.append(RADICE / sez["contesti"])
    return file


def chunks(cfg: dict, tecnica: str) -> list[Chunk]:
    """Chunk di una tecnica.
    - late non ha testo proprio: usa quello del fixed (cambiano solo gli embedding);
    - contextual (e varianti come contextual_400): chunk della base con davanti il
      contesto generato dall'LLM. Gli offset restano quelli del chunk, quindi la
      rilevanza non cambia."""
    base = leggi_chunks(file_ingresso(cfg, tecnica)[0])[0]
    sez = contestuale(cfg, tecnica)
    if not sez:
        return base
    contesti = leggi_contesti(file_ingresso(cfg, tecnica)[1])
    sbagliati = sum(1 for i, c in enumerate(base) if i not in contesti or contesti[i].doc != c.doc)
    if sbagliati or len(contesti) != len(base):
        raise ValueError(f"contesti non allineati ai chunk di {sez['base']}: {sbagliati} chunk "
                         f"senza contesto o con documento diverso ({len(contesti)} contesti, {len(base)} chunk)")
    return [replace(c, testo=testo_contestuale(contesti[i].contesto, c.testo)) for i, c in enumerate(base)]
