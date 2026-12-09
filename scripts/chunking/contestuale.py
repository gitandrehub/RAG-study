"""Contextual retrieval (Anthropic, https://www.anthropic.com/research/contextual-retrieval):
a ogni chunk si antepone un breve contesto, generato da un LLM che legge il
documento intero, per collocarlo nel documento.

Qui c'è solo la parte senza rete: prompt, fasce orarie di DeepSeek, lettura e
scrittura dei contesti, testo da indicizzare. Le chiamate stanno in
scripts/chunking/genera_contesti.py.
"""

import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

# Prompt dell'articolo, parola per parola, con una sola frase aggiunta sulla
# lunghezza ("Keep it to 50-70 tokens."). Il documento è in testa: la cache di
# DeepSeek lavora sul prefisso, quindi i chunk dello stesso documento lo riusano.
PROMPT = (
    "<document>\n{documento}\n</document>\n"
    "Here is the chunk we want to situate within the whole document\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context to situate this chunk within the overall document "
    "for the purposes of improving search retrieval of the chunk. Keep it to 50-70 tokens. "
    "Answer only with the succinct context and nothing else."
)

# Ore di punta di DeepSeek (UTC, lunedì-venerdì) in cui i prezzi raddoppiano,
# dall'API dei modelli di OpenRouter il 5 dicembre 2026: [inizio, fine).
FASCE_DI_PUNTA = ((1, 4), (6, 10))


def prompt(documento: str, chunk: str) -> str:
    return PROMPT.format(documento=documento, chunk=chunk)


def in_fascia_di_punta(t: datetime) -> bool:
    """`t` in UTC."""
    return t.weekday() < 5 and any(a <= t.hour < b for a, b in FASCE_DI_PUNTA)


def fine_fascia(t: datetime) -> datetime:
    """Quando finisce la fascia di punta in cui cade `t` (`t` stesso se non ci cade)."""
    for a, b in FASCE_DI_PUNTA:
        if t.weekday() < 5 and a <= t.hour < b:
            return t.replace(hour=b, minute=0, second=0, microsecond=0)
    return t


@dataclass(frozen=True)
class Contesto:
    indice: int  # posizione del chunk nei chunk della base (fixed_450)
    doc: str
    contesto: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    costo: float | None  # dollari, da usage.cost di OpenRouter; None se manca
    errore: str | None


def aggiungi_contesto(percorso: Path, c: Contesto) -> None:
    """Una riga JSON per chunk, in append: un'interruzione lascia al più
    l'ultima riga incompleta, che `leggi_contesti` scarta."""
    percorso.parent.mkdir(parents=True, exist_ok=True)
    with percorso.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def leggi_contesti(percorso: Path) -> dict[int, Contesto]:
    if not percorso.exists():
        return {}
    out: dict[int, Contesto] = {}
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        try:
            c = Contesto(**json.loads(riga))
        except (json.JSONDecodeError, TypeError):
            continue  # riga troncata da un'interruzione
        out[c.indice] = c
    return out


def testo_contestuale(contesto: str, chunk: str) -> str:
    """Testo da indicizzare: contesto, riga vuota, chunk (come nel cookbook di Anthropic)."""
    return f"{contesto}\n\n{chunk}" if contesto else chunk


def riepilogo_token(testi: list[str], conta: Callable[[str], int]) -> dict[str, float]:
    n = sorted(conta(t) for t in testi)
    p90 = statistics.quantiles(n, n=10, method="inclusive")[-1] if len(n) > 1 else n[0]
    return {"n": len(n), "min": n[0], "mediana": statistics.median(n), "p90": round(p90, 2),
            "max": n[-1], "oltre_70": sum(x > 70 for x in n)}
