"""Prompt del RAG rigoroso, riconoscimento dell'astensione e delle citazioni.

Il modello risponde solo dai chunk numerati che riceve e cita [n] dopo ogni
affermazione; se i chunk non bastano scrive esattamente ASTENSIONE. La frase è
fissa perché l'astensione va riconosciuta senza un giudice."""

import re

from chunking.tipi import Chunk

ASTENSIONE = "I cannot answer this question from the provided documents."

_SISTEMA = """You are a question-answering assistant for university course material.
Answer the question using ONLY the numbered documents provided by the user.

Rules:
- Use only information stated in the documents. Do not use your own knowledge, even if you know the answer.
- After every statement, cite the document(s) that support it with their number in square brackets, e.g. [1] or [2][4].
- Be concise: answer in a few sentences, in English.{limite}
- If the documents do not contain the information needed to answer, reply exactly with this sentence and nothing else:
{astensione}"""
SISTEMA = _SISTEMA.format(limite="", astensione=ASTENSIONE)  # prompt del piano 07, senza limite


def sistema(max_token: int | None = None) -> str:
    """Messaggio di sistema; con `max_token` chiede una risposta di al massimo
    quel numero di token (in parole: circa 3/4). Il limite sta nel prompt e non
    in max_tokens dell'API, che taglierebbe la risposta a metà."""
    if max_token is None:
        return SISTEMA
    limite = f" Keep the answer within {max_token} tokens (about {round(max_token * 0.75)} words)."
    return _SISTEMA.format(limite=limite, astensione=ASTENSIONE)


_CITAZIONE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def messaggi(domanda: str, chunk: list[Chunk], max_token: int | None = None) -> list[dict]:
    """Messaggi system + user (formato OpenAI). Il numero di un documento è la
    posizione del chunk nella lista, da 1; la fonte è il percorso del documento."""
    documenti = "\n\n".join(f"[{i}] (source: {c.doc})\n{c.testo}" for i, c in enumerate(chunk, 1))
    utente = f"Documents:\n\n{documenti}\n\nQuestion: {domanda}"
    return [{"role": "system", "content": sistema(max_token)}, {"role": "user", "content": utente}]


def _normalizza(testo: str) -> str:
    return " ".join(testo.split()).rstrip(".").lower()


def e_astensione(testo: str) -> bool:
    """Vero solo se la risposta è la frase di astensione e nient'altro
    (maiuscole, spazi e punto finale ignorati)."""
    return _normalizza(testo) == _normalizza(ASTENSIONE)


def citazioni(testo: str, n_chunk: int) -> list[int]:
    """Numeri dei documenti citati (1..n_chunk), senza ripetizioni, in ordine di
    comparsa. Quelli fuori intervallo si scartano: il modello li ha inventati."""
    visti: list[int] = []
    for gruppo in _CITAZIONE.findall(testo):
        for n in (int(x) for x in gruppo.split(",")):
            if 1 <= n <= n_chunk and n not in visti:
                visti.append(n)
    return visti
