"""Genera il contesto di ogni chunk per il contextual retrieval.

Uso:
    python scripts/chunking/genera_contesti.py                         # tutti i chunk mancanti
    python scripts/chunking/genera_contesti.py --documento <percorso>  # solo quel documento (ripetibile)
    python scripts/chunking/genera_contesti.py --campione 10           # stampa 10 contesti a caso ed esce
    python scripts/chunking/genera_contesti.py --tecnica contextual_400 # variante: base e uscita da [contextual_400]

Per ogni chunk della base (config/retrieval.toml, [<tecnica>].base) chiede a
DeepSeek, via OpenRouter, un contesto breve che lo collochi nel documento
intero (prompt in chunking/contestuale.py). Una riga per chunk nel file
[<tecnica>].contesti (per contextual: risultati/chunking/contextual/contesti.jsonl);
i chunk già presenti si saltano. Modello, parametri e budget vengono sempre da [contextual].

- Per ogni documento la prima chiamata va da sola (scrive il documento nella
  cache di DeepSeek), le altre partono in parallelo e lo leggono dalla cache.
- Non inizia un documento nelle ore di punta di DeepSeek: aspetta che finiscano.
- Si ferma quando la spesa (usage.cost di OpenRouter, comprese le esecuzioni
  precedenti) supera il tetto.
- La chiave si legge dalla voce `open-router` del file .env e non si stampa.
"""

import argparse
import json
import random
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.archivio import leggi_chunks  # noqa: E402
from chunking.contestuale import (Contesto, aggiungi_contesto, fine_fascia,  # noqa: E402
                                  in_fascia_di_punta, leggi_contesti, prompt,
                                  riepilogo_token)
from chunking.tipi import Chunk  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
PARAMETRI_DEFAULT = {"modello": "deepseek/deepseek-v4.1-flash-1017", "fornitore": "deepseek",
                     "max_tokens": 200, "temperature": 0}
TENTATIVI = 5


def chiave_openrouter(percorso_env: Path) -> str:
    for riga in percorso_env.read_text(encoding="utf-8").splitlines():
        nome, sep, valore = riga.partition("=")
        if sep and nome.strip() == "open-router":
            return valore.strip().strip('"').strip("'")
    raise KeyError(f"manca la voce 'open-router' in {percorso_env.name}")


def chiama(sessione, chiave: str, testo: str, parametri: dict, attendi: Callable[[float], None] = time.sleep) -> Contesto:
    """Una richiesta a OpenRouter. Riprova su 429, 5xx ed errori di rete; un
    altro errore HTTP (chiave sbagliata, richiesta non valida) ferma tutto."""
    import requests

    corpo = {
        "model": parametri["modello"],
        "messages": [{"role": "user", "content": testo}],
        "provider": {"order": [parametri["fornitore"]], "allow_fallbacks": False},
        "reasoning": {"enabled": False},
        "usage": {"include": True},
        "temperature": parametri["temperature"],
        "max_tokens": parametri["max_tokens"],
    }
    intestazioni = {"Authorization": f"Bearer {chiave}", "Content-Type": "application/json"}
    for tentativo in range(TENTATIVI):
        try:
            r = sessione.post(URL, headers=intestazioni, json=corpo, timeout=300)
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
        testo_out = ((dati.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        testo_out = testo_out.strip()
        return Contesto(-1, "", testo_out, int(uso.get("prompt_tokens") or 0),
                        int((uso.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                        int(uso.get("completion_tokens") or 0), uso.get("cost"),
                        None if testo_out else "risposta vuota")
    raise AssertionError("non raggiungibile")


def genera(chunks: list[Chunk], docs: dict[str, str], uscita: Path, chiama_fn: Callable[[str], Contesto],
           budget: float, paralleli: int = 8, documenti: list[str] | None = None,
           adesso: Callable[[], datetime] = lambda: datetime.now(timezone.utc).replace(tzinfo=None),
           attendi: Callable[[float], None] = time.sleep) -> dict:
    """Contesti dei chunk mancanti, un documento alla volta. `chunks[i]` ha
    indice di contesto `i`. Restituisce il riepilogo dell'esecuzione."""
    fatti = leggi_contesti(uscita)
    gia = len(fatti)
    costo = sum(c.costo or 0 for c in fatti.values())
    lock = threading.Lock()
    stato = {"fatti_ora": 0, "fermo": costo >= budget}

    per_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        if i not in fatti and (documenti is None or c.doc in documenti):
            per_doc.setdefault(c.doc, []).append(i)

    def uno(i: int) -> None:
        nonlocal costo
        if stato["fermo"]:
            return
        c = chunks[i]
        risultato = replace(chiama_fn(prompt(docs[c.doc], c.testo)), indice=i, doc=c.doc)
        with lock:
            aggiungi_contesto(uscita, risultato)
            fatti[i] = risultato
            costo += risultato.costo or 0
            stato["fatti_ora"] += 1
            if costo >= budget:
                stato["fermo"] = True

    with ThreadPoolExecutor(paralleli) as pool:
        for n, (doc, indici) in enumerate(per_doc.items(), 1):
            if stato["fermo"]:
                break
            t = adesso()
            if in_fascia_di_punta(t):
                attesa = (fine_fascia(t) - t).total_seconds()
                print(f"ore di punta di DeepSeek: aspetto {attesa / 60:.0f} minuti", flush=True)
                attendi(attesa)
            uno(indici[0])  # da solo: scrive il documento in cache
            for f in [pool.submit(uno, i) for i in indici[1:]]:
                f.result()
            print(f"  [{n}/{len(per_doc)}] {doc}: {len(indici)} chunk, spesa totale ${costo:.4f}", flush=True)

    tutti = [fatti[i] for i in sorted(fatti)]
    prompt_tot = sum(c.prompt_tokens for c in tutti)
    return {
        "chunk_totali": len(chunks),
        "con_contesto": sum(1 for c in tutti if c.contesto),
        "gia_fatti": gia,
        "fatti_ora": stato["fatti_ora"],
        "mancanti": len(chunks) - len(fatti),
        "errori": sum(1 for c in tutti if c.errore),
        "costo_totale": round(costo, 6),
        "chunk_senza_costo": sum(1 for c in tutti if c.costo is None),
        "quota_token_da_cache": round(sum(c.cached_tokens for c in tutti) / prompt_tot, 4) if prompt_tot else None,
        "token_prompt": prompt_tot,
        "token_risposta": sum(c.completion_tokens for c in tutti),
        "fermato_per_budget": bool(stato["fermo"]),
    }


def main(argv: list[str]) -> None:
    from chunking.corpus import carica_corpus
    from retrieval import dati

    cfg = dati.config()
    c = cfg["contextual"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--documento", action="append", help="percorso del documento (relativo a db/)")
    ap.add_argument("--budget", type=float, default=c["budget"], help="tetto di spesa in dollari")
    ap.add_argument("--paralleli", type=int, default=c["paralleli"])
    ap.add_argument("--campione", type=int, help="stampa N contesti a caso ed esce")
    ap.add_argument("--tecnica", default="contextual", help="sezione di config con base e contesti (es. contextual_400)")
    args = ap.parse_args(argv)

    sez = dati.contestuale(cfg, args.tecnica)
    if sez is None:
        raise SystemExit(f"--tecnica deve essere contextual o una sua variante, non {args.tecnica!r}")
    chunks = dati.chunks(cfg, sez["base"])
    uscita = RADICE / sez["contesti"]
    uscita.parent.mkdir(parents=True, exist_ok=True)
    if args.campione:
        fatti = leggi_contesti(uscita)
        for i in random.Random(0).sample(sorted(fatti), min(args.campione, len(fatti))):
            print(f"--- {chunks[i].doc} #{i}\nCONTESTO: {fatti[i].contesto}\nCHUNK: {chunks[i].testo[:300]}...\n")
        return

    import requests

    docs = {d.percorso: d.testo for d in carica_corpus(RADICE / cfg["ingressi"]["corpus"])}
    chiave = chiave_openrouter(RADICE / ".env")
    parametri = {k: c[k] for k in PARAMETRI_DEFAULT}
    sessione = requests.Session()
    sessione.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.paralleli + 2))
    t0 = time.perf_counter()
    riepilogo = genera(chunks, docs, uscita, lambda testo: chiama(sessione, chiave, testo, parametri),
                       args.budget, args.paralleli, args.documento)
    riepilogo["durata_s"] = round(time.perf_counter() - t0, 1)

    from transformers import BertTokenizerFast

    tok = BertTokenizerFast.from_pretrained(cfg["dpr"]["contesto"])
    fatti = leggi_contesti(uscita)
    info = {"parametri": parametri, "base": sez["base"], "ultima_esecuzione": riepilogo,
            "token_contesti_bert": riepilogo_token([f.contesto for f in fatti.values() if f.contesto],
                                                   lambda s: len(tok(s, add_special_tokens=False)["input_ids"]))
            if any(f.contesto for f in fatti.values()) else None}
    (uscita.parent / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
