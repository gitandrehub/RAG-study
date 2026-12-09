"""Una chiamata di chat a OpenRouter, con i tentativi su errori temporanei.

Thread-safe se ogni thread passa la stessa `requests.Session` (le sessioni
reggono richieste concorrenti con un pool di connessioni adeguato)."""

import time
from collections.abc import Callable
from dataclasses import dataclass

URL = "https://openrouter.ai/api/v1/chat/completions"
TENTATIVI = 5


@dataclass(frozen=True)
class Risposta:
    testo: str
    prompt_tokens: int
    completion_tokens: int      # comprende i token di ragionamento
    reasoning_tokens: int
    costo: float | None         # dollari, da usage.cost
    fornitore: str | None       # chi ha servito il modello: la quantizzazione dipende da lui
    latenza_s: float            # dall'invio alla risposta, tentativi compresi
    errore: str | None


def chiama(sessione, chiave: str, modello: str, messaggi: list[dict], temperature: float, max_tokens: int,
           attendi: Callable[[float], None] = time.sleep,
           orologio: Callable[[], float] = time.perf_counter) -> Risposta:
    """Riprova su 429, 5xx ed errori di rete (attesa 2**tentativo); un altro errore
    HTTP, come chiave o modello sbagliati, solleva RuntimeError e ferma tutto.
    Il ragionamento non si tocca: ogni modello usa il suo comportamento predefinito."""
    import requests

    corpo = {"model": modello, "messages": messaggi, "temperature": temperature,
             "max_tokens": max_tokens, "usage": {"include": True}}
    intestazioni = {"Authorization": f"Bearer {chiave}", "Content-Type": "application/json"}
    t0 = orologio()
    for tentativo in range(TENTATIVI):
        try:
            r = sessione.post(URL, headers=intestazioni, json=corpo, timeout=600)
        except requests.RequestException:
            if tentativo == TENTATIVI - 1:
                raise
            attendi(2 ** tentativo)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if tentativo == TENTATIVI - 1:
                raise RuntimeError(f"OpenRouter: HTTP {r.status_code} dopo {TENTATIVI} tentativi")
            attendi(2 ** tentativo)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"OpenRouter: HTTP {r.status_code}: {r.text[:300]}")
        dati = r.json()
        if "error" in dati:
            raise RuntimeError(f"OpenRouter: {dati['error']}")
        uso = dati.get("usage") or {}
        testo = (((dati.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return Risposta(
            testo=testo,
            prompt_tokens=int(uso.get("prompt_tokens") or 0),
            completion_tokens=int(uso.get("completion_tokens") or 0),
            reasoning_tokens=int((uso.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            costo=uso.get("cost"),
            fornitore=dati.get("provider"),
            latenza_s=round(orologio() - t0, 3),
            errore=None if testo else "risposta vuota",
        )
    raise AssertionError("non raggiungibile")
