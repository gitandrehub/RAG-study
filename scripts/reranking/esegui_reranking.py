"""Reranking dei candidati dell'ibrido. Pensato per Colab con GPU.

Uso:
    python scripts/reranking/esegui_reranking.py                          # tutti i modelli di config/reranking.toml
    python scripts/reranking/esegui_reranking.py --modelli bge_reranker_v2_m3 qwen3_reranker_4b
    python scripts/reranking/esegui_reranking.py --rifai                  # rifà anche i modelli già fatti

Legge risultati/retrieval/<partenza>/ranking.jsonl (config/reranking.toml), riordina
con ogni reranker i primi `candidati` chunk di ogni domanda (testo = quello indicizzato
del chunking, cioè contesto + chunk per il contextual) e scrive
risultati/reranking/<modello>/ranking.jsonl: per domanda i candidati riordinati con il
punteggio del reranker, poi le posizioni successive dell'ibrido invariate; info.json
con dispositivo, dtype, tempi, picco di memoria della GPU e troncati.

Un modello che non si carica o dà punteggi non finiti viene saltato: l'errore va in
risultati/reranking/esecuzione.json e gli altri modelli proseguono.
"""

import argparse
import gc
import json
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from reranking.reranker import riordina  # noqa: E402


def controlla_partenza(cartella: Path, chunking: str) -> None:
    """Il ranking di partenza deve essere del chunking da cui si prendono i testi:
    gli id dei chunk sono posizioni in chunks.jsonl."""
    info = json.loads((cartella / "info.json").read_text(encoding="utf-8"))
    if info.get("chunking") != chunking:
        raise ValueError(f"la partenza {cartella.name} è del chunking {info.get('chunking')!r}, non {chunking!r}")


def riordina_domande(partenza: list[dict], reranker, domande: dict[str, str], testi: list[str], n: int,
                     avanzamento: Callable[[int, int], None] | None = None) -> list[dict]:
    """Per ogni domanda riordina i primi `n` candidati; dal (n+1)-esimo l'ordine resta quello della partenza.
    `avanzamento(fatte, totale)` viene chiamata dopo ogni domanda."""
    righe = []
    for j, r in enumerate(partenza, 1):
        candidati, resto = r["chunk"][:n], r["chunk"][n:]
        nuovi = riordina(candidati, reranker.punteggi(domande[r["id"]], [testi[c] for c in candidati]))
        righe.append({"id": r["id"], "chunk": [c for c, _ in nuovi] + list(resto),
                      "punteggi": [round(p, 6) for _, p in nuovi]})
        if avanzamento:
            avanzamento(j, len(partenza))
    return righe


def _picco_gpu_mb() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    return int(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None


def _azzera_gpu() -> None:
    gc.collect()  # libera davvero il modello precedente prima di svuotare la cache della GPU
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def esegui_modelli(nomi: list[str], crea_fn: Callable[[str], object], partenza: list[dict], domande: dict[str, str],
                   testi: list[str], n: int, uscita: Path, rifai: bool, info_extra: Callable[[str, object], dict] = None
                   ) -> dict[str, str]:
    """Esegue i reranker uno alla volta; restituisce l'esito per modello ("ok", "già fatto" o l'errore)."""
    esiti: dict[str, str] = {}
    for nome in nomi:
        cartella = uscita / nome
        if (cartella / "ranking.jsonl").exists() and not rifai:
            print(f"{nome}: già fatto, salto", flush=True)
            esiti[nome] = "già fatto"
            continue
        print(f"{nome}: carico il modello", flush=True)
        _azzera_gpu()
        try:
            t0 = time.perf_counter()
            reranker = crea_fn(nome)
            t1 = time.perf_counter()
            print(f"{nome}: caricato in {t1 - t0:.0f} s su {_dove(reranker)}", flush=True)

            def avanzamento(fatte: int, totale: int) -> None:
                if fatte % 10 == 0 or fatte == totale:
                    print(f"  {nome}: {fatte}/{totale} domande, {time.perf_counter() - t1:.0f} s", flush=True)

            righe = riordina_domande(partenza, reranker, domande, testi, n, avanzamento)
            t2 = time.perf_counter()
        except Exception as e:  # noqa: BLE001 - un modello rotto non deve fermare gli altri
            esiti[nome] = f"{type(e).__name__}: {e}"
            print(f"{nome}: ERRORE, salto\n{traceback.format_exc()}", flush=True)
            continue
        info = {"modello": nome, "partenza_candidati": n, "n_domande": len(righe),
                "tempo_caricamento_s": round(t1 - t0, 1), "ms_per_domanda": round((t2 - t1) / len(righe) * 1000, 1),
                "picco_gpu_mb": _picco_gpu_mb(), "troncati": getattr(reranker, "troncati", None),
                "coppie": len(righe) * n, **(info_extra(nome, reranker) if info_extra else {})}
        cartella.mkdir(parents=True, exist_ok=True)
        with (cartella / "ranking.jsonl").open("w", encoding="utf-8") as f:
            for r in righe:
                f.write(json.dumps(r) + "\n")
        (cartella / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{nome}: ok, {info['ms_per_domanda']} ms per domanda, troncati {info['troncati']}", flush=True)
        esiti[nome] = "ok"
        del reranker
        _azzera_gpu()
    return esiti


def _dove(reranker) -> str:
    """Dispositivo e dtype dei pesi del modello caricato (per vedere subito se è sulla GPU)."""
    modello = getattr(reranker, "_modello", None)
    try:
        p = next(modello.parameters())
        return f"{p.device} ({p.dtype})"
    except (AttributeError, StopIteration, TypeError):
        return str(getattr(reranker, "_dev", "?"))


def main(argv: list[str]) -> None:
    from chunking.config import carica_config
    from retrieval import dati
    from retrieval.dispositivo import DISPOSITIVI, descrizione
    from reranking.reranker import crea

    cfg = carica_config(RADICE / "config" / "reranking.toml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelli", nargs="+", default=cfg["modelli"], choices=list(cfg["reranker"]))
    ap.add_argument("--dispositivo", choices=DISPOSITIVI, default="auto")
    ap.add_argument("--rifai", action="store_true")
    args = ap.parse_args(argv)

    import torch

    print(f"torch {torch.__version__}, CUDA disponibile: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)
    if args.dispositivo == "auto" and not torch.cuda.is_available():
        print("ATTENZIONE: nessuna GPU, i reranker girano su CPU (lento)", flush=True)
    cfg_r = dati.config()
    cartella = RADICE / cfg_r["uscita"]["cartella"] / cfg["partenza"]
    controlla_partenza(cartella, cfg["chunking"])
    partenza = [json.loads(r) for r in (cartella / "ranking.jsonl").read_text(encoding="utf-8").splitlines() if r.strip()]
    domande = {d["id"]: d["domanda"] for d in dati.domande(cfg_r)}
    testi = [c.testo for c in dati.chunks(cfg_r, cfg["chunking"])]
    uscita = RADICE / cfg["uscita"]

    def extra(nome: str, r) -> dict:
        s = cfg["reranker"][nome]
        out = {"repo": s["repo"], "tipo": s["tipo"], "dtype": "—" if s["tipo"] == "openrouter" else s.get("dtype", "fp16"),
               "max_token": s.get("max_token", cfg["max_token"]), "dispositivo": descrizione(r._dev),
               "partenza": cfg["partenza"], "chunking": cfg["chunking"]}
        if s["tipo"] == "openrouter":  # costo dichiarato da OpenRouter e fornitore che ha risposto
            out |= {"costo_usd": round(r.costo, 6), "richieste": r.richieste, "fornitore": r.fornitore}
        return out

    esiti = esegui_modelli(args.modelli, lambda nome: crea(nome, cfg, args.dispositivo), partenza, domande, testi,
                           cfg["candidati"], uscita, args.rifai, extra)
    uscita.mkdir(parents=True, exist_ok=True)
    precedenti = {}
    f = uscita / "esecuzione.json"
    if f.exists():
        precedenti = json.loads(f.read_text(encoding="utf-8"))
    f.write_text(json.dumps({**precedenti, **esiti}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(esiti, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
