"""Lettura della configurazione TOML (stdlib, nessuna dipendenza in più)."""

import tomllib
from pathlib import Path


def carica_config(percorso: Path) -> dict:
    with percorso.open("rb") as f:
        return tomllib.load(f)
