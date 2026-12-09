"""Risposte dei modelli alle domande del dataset, in RAG rigoroso.

Uso:
    python scripts/generazione/esegui_generazione.py                       # tutti i modelli, tutte le domande
    python scripts/generazione/esegui_generazione.py --modelli kimi_k3     # solo alcuni modelli
    python scripts/generazione/esegui_generazione.py --domande 3           # prova: le prime 3 domande
    python scripts/generazione/esegui_generazione.py --riepilogo           # solo risultati/generazione/riepilogo.txt
    python scripts/generazione/esegui_generazione.py --ranking risultati/retrieval/contextual__ibrido_somma/ranking.jsonl         --soglia "" --uscita risultati/generazione_90_ibrido   # variante: senza reranker

Per ogni domanda prende i primi k chunk del ranking di nemotron con punteggio
>= soglia (config/generazione.toml). Se non ne resta nessuno non chiama l'LLM e
registra l'astensione. Altrimenti passa i chunk al modello con il prompt di
generazione/prompt.py.

Scrive risultati/generazione/<modello>/risposte.jsonl (una riga per domanda) e
info.json. Le domande già presenti si saltano. Si ferma quando la spesa di tutti
i modelli, comprese le esecuzioni precedenti, raggiunge il budget.
"""

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.tipi import Chunk  # noqa: E402
from generazione.contesto import seleziona  # noqa: E402
from generazione.openrouter import Risposta  # noqa: E402
from generazione.prompt import ASTENSIONE, citazioni, e_astensione, messaggi  # noqa: E402


def _leggi_righe(percorso: Path) -> list[dict]:
    if not percorso.exists():
        return []
    return [json.loads(r) for r in percorso.read_text(encoding="utf-8").splitlines() if r.strip()]


def spesa_gia_fatta(uscita: Path) -> float:
    """Spesa scritta finora in tutti i risposte.jsonl sotto `uscita`."""
    return sum(r.get("costo") or 0 for f in uscita.glob("*/risposte.jsonl") for r in _leggi_righe(f))


def _riga(d: dict, dati: list[int], r: Risposta | None) -> dict:
    if r is None:  # nessun chunk sopra la soglia: nessuna chiamata
        return {"id": d["id"], "risposta": ASTENSIONE, "astenuto": True, "chiamato": False, "chunk_dati": [],
                "citati": [], "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "costo": 0,
                "fornitore": None, "latenza_s": 0.0, "errore": None}
    return {"id": d["id"], "risposta": r.testo, "astenuto": e_astensione(r.testo), "chiamato": True,
            "chunk_dati": dati, "citati": [dati[n - 1] for n in citazioni(r.testo, len(dati))],
            "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
            "reasoning_tokens": r.reasoning_tokens, "costo": r.costo, "fornitore": r.fornitore,
            "latenza_s": r.latenza_s, "errore": r.errore}


def riepilogo(righe: list[dict]) -> dict:
    """Conteggi, costo, latenza e token di un modello (latenza e token solo sulle domande chiamate)."""
    chiamate = [r for r in righe if r["chiamato"]]
    lat = [r["latenza_s"] for r in chiamate]
    risposte = [r for r in chiamate if not r["astenuto"] and not r["errore"]]
    media = lambda campo: round(float(np.mean([r[campo] for r in chiamate])), 1) if chiamate else None  # noqa: E731
    return {
        "domande": len(righe),
        "astenuti": sum(1 for r in righe if r["astenuto"]),
        "non_chiamati": len(righe) - len(chiamate),
        "errori": sum(1 for r in righe if r["errore"]),
        "risposte_senza_citazioni": sum(1 for r in risposte if not r["citati"]),
        "costo": round(sum(r["costo"] or 0 for r in righe), 6),
        "senza_costo": sum(1 for r in chiamate if r["costo"] is None),
        "latenza_p50_s": round(float(np.percentile(lat, 50)), 2) if lat else None,
        "latenza_p95_s": round(float(np.percentile(lat, 95)), 2) if lat else None,
        "prompt_tokens_medi": media("prompt_tokens"),
        "completion_tokens_medi": media("completion_tokens"),
        "reasoning_tokens_medi": media("reasoning_tokens"),
    }


def genera_modello(domande: list[dict], ranking: dict[str, dict], chunks: list[Chunk], uscita: Path,
                   chiama_fn: Callable[[list[dict]], Risposta], k: int, soglia: float | None,
                   budget_residuo: float, paralleli: int, max_token_risposta: int | None = None) -> dict:
    """Risposte di un modello alle domande mancanti in uscita/risposte.jsonl.
    `chiama_fn` può girare in più thread insieme; la scrittura del file è sotto lock.
    Le righe restano nell'ordine delle domande a fine esecuzione."""
    uscita.mkdir(parents=True, exist_ok=True)
    file = uscita / "risposte.jsonl"
    fatte = {r["id"]: r for r in _leggi_righe(file)}
    lock = threading.Lock()
    stato = {"spesa": 0.0, "fatte_ora": 0, "fermo": budget_residuo <= 0}

    def una(d: dict) -> None:
        if stato["fermo"]:
            return
        dati = seleziona(ranking[d["id"]], k, soglia)
        r = chiama_fn(messaggi(d["domanda"], [chunks[c] for c in dati], max_token_risposta)) if dati else None
        riga = _riga(d, dati, r)
        with lock:
            fatte[d["id"]] = riga
            with file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(riga, ensure_ascii=False) + "\n")
            stato["spesa"] += riga["costo"] or 0
            stato["fatte_ora"] += 1
            if stato["spesa"] >= budget_residuo:
                stato["fermo"] = True

    mancanti = [d for d in domande if d["id"] not in fatte]
    with ThreadPoolExecutor(paralleli) as pool:
        for f in [pool.submit(una, d) for d in mancanti]:
            f.result()

    ordine = {d["id"]: i for i, d in enumerate(domande)}
    righe = sorted(fatte.values(), key=lambda r: ordine.get(r["id"], len(ordine)))
    with file.open("w", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {**riepilogo(righe), "fatte_ora": stato["fatte_ora"], "spesa_ora": round(stato["spesa"], 6),
            "fermato_per_budget": bool(stato["fermo"])}


def scrivi_riepilogo(cfg: dict, uscita: Path) -> str:
    """Tabella dei modelli in uscita/riepilogo.txt (una riga per modello in config)."""
    campi = ["domande", "astenuti", "non_chiamati", "errori", "risposte_senza_citazioni", "costo",
             "latenza_p50_s", "latenza_p95_s", "prompt_tokens_medi", "completion_tokens_medi", "reasoning_tokens_medi"]
    righe = [f"Generazione RAG rigorosa — k = {cfg['k']}, soglia = {cfg['soglia']}, "
             f"limite risposta = {cfg['max_token_risposta']} token, ranking {cfg['ranking']}", "",
             " | ".join(["modello", "gruppo"] + campi)]
    for nome in cfg["modelli"]:
        dati = _leggi_righe(uscita / nome / "risposte.jsonl")
        if not dati:
            continue
        r = riepilogo(dati)
        righe.append(" | ".join([nome, cfg["modello"][nome]["gruppo"]] + [str(r[c]) for c in campi]))
    testo = "\n".join(righe) + "\n"
    (uscita / "riepilogo.txt").write_text(testo, encoding="utf-8")
    return testo


def main(argv: list[str]) -> None:
    from generazione.contesto import config
    from generazione.openrouter import chiama
    from retrieval import dati
    from reranking.reranker import chiave_env

    cfg = config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelli", nargs="+", default=cfg["modelli"], choices=cfg["modelli"])
    ap.add_argument("--domande", type=int, help="solo le prime N domande (prova)")
    ap.add_argument("--budget", type=float, default=cfg["budget"], help="tetto di spesa in dollari, tutti i modelli")
    ap.add_argument("--paralleli", type=int, default=cfg["paralleli"])
    ap.add_argument("--riepilogo", action="store_true", help="scrive solo riepilogo.txt ed esce")
    ap.add_argument("--ranking", help="ranking.jsonl al posto di quello in config (stesso chunking)")
    ap.add_argument("--soglia", help='punteggio minimo al posto di quello in config; "" = nessun filtro')
    ap.add_argument("--uscita", help="cartella dei risultati al posto di quella in config")
    args = ap.parse_args(argv)
    # varianti da riga di comando: la config resta quella della pipeline principale
    if args.ranking:
        cfg["ranking"] = args.ranking
    if args.soglia is not None:
        cfg["soglia"] = None if args.soglia == "" else float(args.soglia)
    if args.uscita:
        cfg["uscita"] = args.uscita

    uscita = RADICE / cfg["uscita"]
    if args.riepilogo:
        print(scrivi_riepilogo(cfg, uscita))
        return

    import requests

    cfg_ret = dati.config()
    # testo del chunk senza il contesto del contextual: all'LLM basta sapere da quale documento viene
    sez = dati.contestuale(cfg_ret, cfg["chunking"])
    chunks = dati.chunks(cfg_ret, sez["base"] if sez else cfg["chunking"])
    domande = dati.domande(cfg_ret)[: args.domande]
    ranking = {r["id"]: r for r in _leggi_righe(RADICE / cfg["ranking"])}
    chiave = chiave_env(RADICE / ".env")
    sessione = requests.Session()
    sessione.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=args.paralleli + 2))

    for nome in args.modelli:
        residuo = args.budget - spesa_gia_fatta(uscita)
        if residuo <= 0:
            print(f"budget di ${args.budget} esaurito: mi fermo prima di {nome}", flush=True)
            break
        m = cfg["modello"][nome]
        print(f"== {nome} ({m['id']}), budget residuo ${residuo:.4f}", flush=True)
        t0 = time.perf_counter()
        riep = genera_modello(
            domande, ranking, chunks, uscita / nome,
            lambda msg, mid=m["id"]: chiama(sessione, chiave, mid, msg, cfg["temperature"], cfg["max_tokens"]),
            cfg["k"], cfg["soglia"], residuo, args.paralleli, cfg["max_token_risposta"])
        riep["durata_s"] = round(time.perf_counter() - t0, 1)
        info = {"modello": nome, "id": m["id"], "gruppo": m["gruppo"], "ranking": cfg["ranking"],
                "chunking": cfg["chunking"], "k": cfg["k"], "soglia": cfg["soglia"],
                "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
                "max_token_risposta": cfg["max_token_risposta"], "riepilogo": riep}
        (uscita / nome / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(riep, indent=2), flush=True)
        if riep["fermato_per_budget"]:
            print("fermato per budget", flush=True)
            break
    print(scrivi_riepilogo(cfg, uscita))


if __name__ == "__main__":
    main(sys.argv[1:])
