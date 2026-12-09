"""Esperimenti di retrieval (piani 03 e 04): ranking dei chunk per ogni domanda,
per ogni combinazione di chunking e retriever, poi valutazione e ablation.

Uso (in locale o su Colab, dalla radice del progetto):
    pip install -r requirements-colab.txt                    # su Colab, a ogni sessione nuova
    python scripts/retrieval/esegui_retrieval.py                       # i chunking di [chunking].da_eseguire + ablation
    python scripts/retrieval/esegui_retrieval.py --tutte               # tutti i chunking di [chunking].tecniche
    python scripts/retrieval/esegui_retrieval.py --chunking late fixed # i chunking indicati
    python scripts/retrieval/esegui_retrieval.py --dispositivo cpu     # forza la CPU (default: auto = CUDA se c'è)
    python scripts/retrieval/esegui_retrieval.py --solo fixed dpr      # una sola combinazione, senza ablation
    python scripts/retrieval/esegui_retrieval.py --rifai               # cancella i ranking già fatti e rifà tutto

Ingressi: config/retrieval.toml, data/dataset/domande.jsonl, i chunks.jsonl dei
chunking scelti (più contesti.jsonl per il contextual) e i .md di db/ (per il
late). Lo script li controlla prima di partire, insieme ai pacchetti Python.

Ogni combinazione gira in un processo separato, così il picco di memoria è il
suo. Scrive risultati/retrieval/<chunking>__<retriever>/ranking.jsonl (i primi
`top_salvati` chunk con punteggio, per domanda) e info.json. Una combinazione
che ha già il ranking viene saltata. BM25 x late è una copia di BM25 x fixed:
il testo dei chunk è lo stesso. Alla fine lancia scripts/retrieval/valuta_retrieval.py
sugli stessi chunking: con tutti scrive risultati/retrieval/ablation.txt e
metriche.json, con una parte ablation__<chunking>...txt e metriche__<chunking>...json,
così non sovrascrive l'ablation completa.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# transformers non deve importare TensorFlow (su Colab c'è, ma qui si usa solo torch):
# evita i suoi messaggi su CUDA, che riguardano TensorFlow e non torch
os.environ.setdefault("USE_TF", "0")

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.corpus import carica_corpus  # noqa: E402
from retrieval import dati  # noqa: E402
from retrieval.dispositivo import DISPOSITIVI, descrizione  # noqa: E402
from retrieval.ranking import ordina  # noqa: E402

RETRIEVER = ("bm25", "dpr", "colbert")
PACCHETTI = ("torch", "transformers", "colbert", "rank_bm25", "nltk")


def pacchetti_mancanti(nomi) -> list[str]:
    import importlib.util

    return [n for n in nomi if importlib.util.find_spec(n) is None]


def scegli_tecniche(cfg: dict, chunking: list[str] | None, tutte: bool) -> list[str]:
    """Chunking da eseguire: quelli indicati, tutti, oppure [chunking].da_eseguire."""
    tecniche = cfg["chunking"]["tecniche"]
    scelte = chunking or (tecniche if tutte else cfg["chunking"]["da_eseguire"])
    sconosciute = [t for t in scelte if t not in tecniche]
    if sconosciute:
        raise SystemExit(f"chunking sconosciuti: {', '.join(sconosciute)} (disponibili: {', '.join(tecniche)})")
    return list(scelte)


def picco_memoria_mb() -> int | None:
    """Picco di memoria RAM del processo: peak_wset su Windows, ru_maxrss su Linux."""
    try:
        import resource  # solo Linux/macOS

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024  # Linux: KB
    except ImportError:
        pass
    try:
        import psutil

        info = psutil.Process(os.getpid()).memory_info()
        return getattr(info, "peak_wset", info.rss) // 2**20
    except ImportError:
        return None


def picco_gpu_mb() -> int | None:
    import torch

    return torch.cuda.max_memory_allocated() // 2**20 if torch.cuda.is_available() else None


def controlla_ingressi(cfg: dict, tecniche: list[str]) -> None:
    """Si ferma subito, con l'elenco, se manca qualche pacchetto o file d'ingresso."""
    pacchetti = pacchetti_mancanti(PACCHETTI)
    if pacchetti:
        raise SystemExit(f"Mancano i pacchetti Python: {', '.join(pacchetti)}\n"
                         "  installali con: pip install -r requirements-colab.txt")
    mancanti = [RADICE / cfg["ingressi"]["domande"]]
    for tecnica in tecniche:
        mancanti += dati.file_ingresso(cfg, tecnica)
    mancanti = [p for p in mancanti if not p.exists()]
    corpus = RADICE / cfg["ingressi"]["corpus"]
    if not list(corpus.glob("**/*.md")):
        mancanti.append(corpus / "**/*.md")
    if mancanti:
        raise SystemExit("Mancano gli ingressi:\n" + "\n".join(f"  {p}" for p in mancanti))


def prepara_nltk() -> None:
    """Scarica le stopword di NLTK se mancano (su Colab non ci sono)."""
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


def per_documento(chunks) -> dict[str, list[int]]:
    gruppi: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(chunks):
        gruppi[c.doc].append(i)
    return gruppi


def esegui(tecnica: str, retriever: str, cfg: dict, dispositivo: str) -> None:
    uscita = RADICE / cfg["uscita"]["cartella"] / f"{tecnica}__{retriever}"
    uscita.mkdir(parents=True, exist_ok=True)
    domande = dati.domande(cfg)
    chunks = dati.chunks(cfg, tecnica)
    testi = [c.testo for c in chunks]
    top = cfg["valutazione"]["top_salvati"]
    info: dict = {"chunking": tecnica, "retriever": retriever, "n_chunk": len(chunks), "n_domande": len(domande),
                  "late": tecnica == "late", "parametri": cfg[retriever]}
    troncati = 0

    t0 = time.perf_counter()
    if retriever == "bm25":
        from retrieval.bm25 import IndiceBM25

        modello = None
        info["dispositivo"] = "cpu"
        info["tempo_caricamento_s"] = 0.0
        t1 = time.perf_counter()
        indice = IndiceBM25(testi, k1=cfg["bm25"]["k1"], b=cfg["bm25"]["b"])
        punteggia = indice.punteggi
    elif retriever == "dpr":
        from retrieval.dpr import DPR

        c = cfg["dpr"]
        modello = DPR(c["domanda"], c["contesto"], c["max_token"], c["late_overlap"], dispositivo)
        info["dispositivo"] = descrizione(modello._dev)
        info["tempo_caricamento_s"] = round(time.perf_counter() - t0, 1)
        t1 = time.perf_counter()
        if tecnica == "late":
            docs = {d.percorso: d for d in carica_corpus(RADICE / cfg["ingressi"]["corpus"])}
            C = np.zeros((len(chunks), 768), dtype=np.float32)
            for doc, ids in per_documento(chunks).items():
                C[ids] = modello.embedding_late(docs[doc].testo, [chunks[i] for i in ids])
        else:
            C, troncati = modello.codifica_chunk(testi)

        def punteggia(q: str) -> np.ndarray:
            return (modello.codifica_domande([q]) @ C.T)[0].astype(np.float64)
    else:
        from retrieval.colbert_ret import ColBERTRet

        c = cfg["colbert"]
        modello = ColBERTRet(c["checkpoint"], c["doc_maxlen"], c["query_maxlen"], c["late_overlap"], dispositivo)
        info["dispositivo"] = descrizione(modello._dev)
        info["tempo_caricamento_s"] = round(time.perf_counter() - t0, 1)
        t1 = time.perf_counter()
        if tecnica == "late":
            docs = {d.percorso: d for d in carica_corpus(RADICE / cfg["ingressi"]["corpus"])}
            vettori: list = [None] * len(chunks)
            for doc, ids in per_documento(chunks).items():
                for i, v in zip(ids, modello.vettori_late(docs[doc].testo, [chunks[i] for i in ids])):
                    vettori[i] = v
        else:
            vettori, troncati = modello.codifica_chunk(testi)
        lotti = modello.prepara(vettori)
        info["vettori_token"] = int(sum(len(v) for v in vettori))

        def punteggia(q: str) -> np.ndarray:
            return modello.punteggi(modello.codifica_domande([q]), lotti, len(chunks))

    info["tempo_indicizzazione_s"] = round(time.perf_counter() - t1, 1)
    t2 = time.perf_counter()
    righe = []
    for d in domande:
        p = punteggia(d["domanda"])
        primi = ordina(p, top)
        righe.append({"id": d["id"], "chunk": primi, "punteggi": [round(float(p[i]), 6) for i in primi]})
    info["tempo_medio_query_ms"] = round((time.perf_counter() - t2) / len(domande) * 1000, 1)
    info["chunk_troncati"] = int(troncati)
    info["quota_troncati"] = round(troncati / len(chunks), 4)
    info["picco_memoria_mb"] = picco_memoria_mb()
    info["picco_memoria_gpu_mb"] = picco_gpu_mb()

    with (uscita / "ranking.jsonl").open("w", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r) + "\n")
    (uscita / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{tecnica} x {retriever} [{info['dispositivo']}]: indicizzazione {info['tempo_indicizzazione_s']} s, "
          f"{info['tempo_medio_query_ms']} ms/query, troncati {troncati}, picco {info['picco_memoria_mb']} MB")


def copia_bm25_late(cfg: dict) -> None:
    base = RADICE / cfg["uscita"]["cartella"]
    sorgente, destinazione = base / "fixed__bm25", base / "late__bm25"
    destinazione.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sorgente / "ranking.jsonl", destinazione / "ranking.jsonl")
    info = json.loads((sorgente / "info.json").read_text(encoding="utf-8"))
    info.update({"chunking": "late", "late": True, "copia_di": "fixed__bm25",
                 "nota": "il testo dei chunk late è quello del fixed e BM25 usa solo il testo"})
    (destinazione / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("late x bm25: copiato da fixed x bm25")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dispositivo", choices=DISPOSITIVI, default="auto")
    ap.add_argument("--solo", nargs=2, metavar=("CHUNKING", "RETRIEVER"), help="una sola combinazione")
    ap.add_argument("--chunking", nargs="+", metavar="CHUNKING", help="solo questi chunking")
    ap.add_argument("--tutte", action="store_true", help="tutti i chunking di [chunking].tecniche")
    ap.add_argument("--rifai", action="store_true", help="cancella i ranking già fatti dei chunking scelti e li rifà")
    args = ap.parse_args(argv)
    cfg = dati.config()
    if args.solo:
        prepara_nltk()
        esegui(*args.solo, cfg, args.dispositivo)
        return

    tecniche = scegli_tecniche(cfg, args.chunking, args.tutte)
    controlla_ingressi(cfg, tecniche)
    prepara_nltk()
    base = RADICE / cfg["uscita"]["cartella"]
    combinazioni = [(t, r) for t in tecniche for r in RETRIEVER]
    if args.rifai:
        for t, r in combinazioni:
            shutil.rmtree(base / f"{t}__{r}", ignore_errors=True)
    for n, (tecnica, retriever) in enumerate(combinazioni, 1):
        print(f"[{n}/{len(combinazioni)}] {tecnica} x {retriever}", flush=True)
        if (base / f"{tecnica}__{retriever}" / "ranking.jsonl").exists():
            print("  già fatto, salto")
            continue
        if tecnica == "late" and retriever == "bm25" and (base / "fixed__bm25" / "ranking.jsonl").exists():
            copia_bm25_late(cfg)
            continue
        # processo separato: il picco di memoria è quello della sola combinazione
        subprocess.run([sys.executable, __file__, "--dispositivo", args.dispositivo, "--solo", tecnica, retriever],
                       check=True)

    subprocess.run([sys.executable, str(RADICE / "scripts" / "valuta_retrieval.py"), "--chunking", *tecniche],
                   check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
