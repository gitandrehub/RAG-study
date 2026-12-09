"""Late chunking come nel paper: retrieval denso con jina-embeddings-v2-small-en,
naive contro late, a più dimensioni di chunk (config/jina_dense.toml).

Uso (su Colab con GPU, dalla radice del progetto):
    pip install -q -r requirements-colab.txt
    python -m pytest -q tests/test_jina_dense.py           # facoltativo, senza GPU né download
    python scripts/retrieval/esegui_jina_dense.py                    # tutte le dimensioni di config
    python scripts/retrieval/esegui_jina_dense.py --dimensioni 128   # solo alcune
    python scripts/retrieval/esegui_jina_dense.py --l-max 4096       # se la GPU va in out of memory

Per ogni dimensione N:
- chunk fixed da N token (10% di overlap) con il chunker fixed di scripts/chunking/fixed.py;
- naive: jina codifica ogni chunk da solo (mean pooling);
- late: jina codifica il documento intero (long late chunking oltre l_max) e
  fa la media dei token di ogni chunk (Günther et al., 2409.04701);
- domanda codificata con lo stesso modello; ranking per coseno su tutti i chunk.

Scrive in risultati/jina_dense/: <N>__naive/ e <N>__late/ con ranking.jsonl
(id dei chunk, come gli altri retriever) e info.json; ablation_jina.txt e
metriche.json con hit, nDCG e MRR @k e il confronto appaiato late - naive.
Una dimensione che ha già i due ranking viene saltata (--rifai per rifarla).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("USE_TF", "0")  # su Colab transformers non deve caricare TensorFlow

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.tipi import Chunk, Documento  # noqa: E402
from retrieval.ranking import ordina  # noqa: E402

METRICHE_J = ("hit", "ndcg", "mrr")


def overlap_token(dimensione: int, quota: float) -> int:
    return round(dimensione * quota)


def per_documento(chunks: list[Chunk]) -> dict[str, list[int]]:
    """Indici dei chunk raggruppati per documento, nell'ordine della lista."""
    gruppi: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        gruppi.setdefault(c.doc, []).append(i)
    return gruppi


def embedding_naive(enc, testi: list[str]) -> np.ndarray:
    """Un vettore per testo, codificato da solo (mean pooling, norma 1)."""
    return np.stack([enc.embedding_testo(t) for t in testi]).astype(np.float32)


def embedding_late_corpus(enc, docs: list[Documento], chunks: list[Chunk], avanzamento=None) -> np.ndarray:
    """Un vettore late per chunk, nell'ordine di `chunks`: ogni documento si
    codifica una volta e i suoi chunk prendono la media dei propri token."""
    from chunking.late import embedding_late

    testi = {d.percorso: d for d in docs}
    gruppi = per_documento(chunks)
    out: np.ndarray | None = None
    for n, (doc, ids) in enumerate(gruppi.items(), 1):
        e = embedding_late(testi[doc], [chunks[i] for i in ids], enc)
        if out is None:
            out = np.zeros((len(chunks), e.shape[1]), dtype=np.float32)
        out[ids] = e
        if avanzamento:
            avanzamento(n, len(gruppi), doc)
    return out if out is not None else np.zeros((0, 0), dtype=np.float32)


def ranking(domande: list[dict], Q: np.ndarray, C: np.ndarray, top: int) -> list[dict]:
    """Primi `top` chunk per coseno (vettori già normalizzati), per domanda."""
    righe = []
    for d, q in zip(domande, Q):
        p = (C @ q).astype(np.float64)
        primi = ordina(p, top)
        righe.append({"id": d["id"], "chunk": primi, "punteggi": [round(float(p[i]), 6) for i in primi]})
    return righe


def metriche_documento(domande: list[dict], ranking: dict[str, list[int]], chunks: list[Chunk], k: int) -> list[dict]:
    """Metriche a livello di documento, come nel paper (sez. 4.1): conta trovare il
    documento giusto, non il passaggio. doc_hit = quota dei documenti con evidenze
    che hanno almeno un chunk nei primi k; doc_mrr = 1 / posizione del primo chunk
    di un documento con evidenze; documenti = documenti distinti nei primi k."""
    righe = []
    for d in domande:
        giusti = {e["doc"] for g in d["gruppi"] for e in g}
        primi = [chunks[i].doc for i in ranking[d["id"]][:k]]
        pos = next((j for j, doc in enumerate(primi) if doc in giusti), None)
        righe.append({"id": d["id"], "tipo": d["tipo"], "doc_hit": len(giusti & set(primi)) / len(giusti),
                      "doc_mrr": 0.0 if pos is None else 1 / (pos + 1), "documenti": len(set(primi))})
    return righe


def coseno_medio(a: np.ndarray, b: np.ndarray) -> float:
    """Coseno medio riga per riga tra due matrici di vettori normalizzati."""
    return float((a * b).sum(axis=1).mean())


def _scrivi(cartella: Path, righe: list[dict], info: dict) -> None:
    cartella.mkdir(parents=True, exist_ok=True)
    with (cartella / "ranking.jsonl").open("w", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r) + "\n")
    (cartella / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def _leggi_ranking(f: Path) -> dict[str, list[int]]:
    return {x["id"]: x["chunk"] for x in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if x}


def esegui_dimensione(n: int, cfg: dict, docs: list[Documento], domande: list[dict], tok, enc, dev: str) -> list[Chunk]:
    """Chunk, embedding naive e late, ranking di una dimensione. Restituisce i chunk."""
    from chunking.fixed import chunk_fixed

    base = RADICE / cfg["uscita"]
    ov = overlap_token(n, cfg["overlap"])
    chunks = [c for d in docs for c in chunk_fixed(d, tok, n, ov)]
    if (base / f"{n}__naive" / "ranking.jsonl").exists() and (base / f"{n}__late" / "ranking.jsonl").exists():
        print(f"{n} token: ranking già presenti, salto", flush=True)
        return chunks
    print(f"== {n} token (overlap {ov}): {len(chunks)} chunk", flush=True)
    comune = {"dimensione": n, "overlap": ov, "n_chunk": len(chunks), "modello": cfg["modello"],
              "dispositivo": dev, "l_max": enc.l_max, "overlap_late": enc.overlap}

    t0 = time.perf_counter()
    Q = embedding_naive(enc, [d["domanda"] for d in domande])
    naive = embedding_naive(enc, [c.testo for c in chunks])
    t_naive = time.perf_counter() - t0
    print(f"  naive: {t_naive:.0f} s", flush=True)

    t0 = time.perf_counter()
    late = embedding_late_corpus(enc, docs, chunks,
                                 lambda i, tot, doc: print(f"  late {i}/{tot} {doc}", flush=True) if i % 10 == 0 else None)
    t_late = time.perf_counter() - t0
    print(f"  late: {t_late:.0f} s", flush=True)

    controllo = None
    vecchio = RADICE / "risultati" / "chunking" / "late" / "embedding.npy"
    if n == 500 and vecchio.exists():  # stessi confini del late del piano 01 (fixed 500/50, su CPU)
        prec = np.load(vecchio)
        if prec.shape == late.shape:
            controllo = round(coseno_medio(prec, late), 6)
            print(f"  controllo: coseno medio con gli embedding late del piano 01 = {controllo}", flush=True)

    top = cfg["top_salvati"]
    _scrivi(base / f"{n}__naive", ranking(domande, Q, naive, top), {**comune, "metodo": "naive",
            "tempo_embedding_s": round(t_naive, 1)})
    _scrivi(base / f"{n}__late", ranking(domande, Q, late, top), {**comune, "metodo": "late",
            "tempo_embedding_s": round(t_late, 1), "coseno_con_late_piano01": controllo})
    return chunks


def valuta(cfg: dict, domande: list[dict], chunks_per_dim: dict[int, list[Chunk]], soglia: float) -> str:
    """Metriche @k di naive e late per ogni dimensione e confronto appaiato late - naive
    (IC 95% bootstrap). Scrive ablation_jina.txt e metriche.json."""
    from retrieval.rilevanza import IndiceChunk
    from retrieval.valutazione import TIPI, aggrega, valuta_domande
    from reranking.valuta_reranking import confronto

    base = RADICE / cfg["uscita"]
    k = cfg["k"]
    metriche: dict = {}
    righe_out = [
        "LATE CHUNKING COME NEL PAPER — retrieval denso con " + cfg["modello"],
        f"Domande: {len(domande)}. k = {k}. Stessa rilevanza delle altre ablation (soglia {soglia}).",
        "naive = ogni chunk codificato da solo; late = documento intero codificato, media dei token del chunk.",
        "",
        "dimensione | metodo |  n chunk | hit@5 | nDCG@5 | MRR@5",
        "-----------+--------+----------+-------+--------+------",
    ]
    confronti = ["", "Confronto appaiato late - naive (stesse domande): Δ media [IC 95%] meglio / peggio / pari"]
    per_doc = ["", "A livello di documento (come nel paper, sez. 4.1): doc-hit@5 / doc-MRR@5 / documenti distinti nei primi 5"]
    per_tipo = ["", "Per tipo di domanda (hit@5 / nDCG@5 / MRR@5)"]
    for n, chunks in chunks_per_dim.items():
        indice = IndiceChunk(chunks)
        r = {}
        rd = {}
        for metodo in ("naive", "late"):
            f = base / f"{n}__{metodo}" / "ranking.jsonl"
            r[metodo] = valuta_domande(domande, _leggi_ranking(f), indice, k, soglia)
            rd[metodo] = metriche_documento(domande, _leggi_ranking(f), chunks, k)
            per_doc.append(f"{n} {metodo}: " + " / ".join(
                f"{np.mean([x[c] for x in rd[metodo]]):.3f}" for c in ("doc_hit", "doc_mrr")) +
                f" / {np.mean([x['documenti'] for x in rd[metodo]]):.2f}")
            a = aggrega(r[metodo])
            metriche[f"{n}__{metodo}"] = {"aggregati": a, "per_domanda": r[metodo], "documento": rd[metodo]}
            t = a["totale"]
            righe_out.append(f"{n:>10} | {metodo:<6} | {len(chunks):>8} | {t['hit'][0]:.3f} | {t['ndcg'][0]:.3f}  "
                             f"| {t['mrr'][0]:.3f}")
            per_tipo.append(f"{n} {metodo}: " + "; ".join(
                f"{tp} {a['per_tipo'][tp]['hit'][0]:.3f} / {a['per_tipo'][tp]['ndcg'][0]:.3f} / "
                f"{a['per_tipo'][tp]['mrr'][0]:.3f}" for tp in TIPI if tp in a["per_tipo"]))
        for m in METRICHE_J:
            d, lo, hi, meglio, peggio, pari = confronto(r["late"], r["naive"], m)
            segno = " *" if lo > 0 or hi < 0 else ""
            confronti.append(f"{n} token, {m}: {d:+.3f} [{lo:+.3f}; {hi:+.3f}]{segno}  {meglio} / {peggio} / {pari}")
        d, lo, hi, meglio, peggio, pari = confronto(rd["late"], rd["naive"], "doc_hit")
        segno = " *" if lo > 0 or hi < 0 else ""
        per_doc.append(f"{n} late - naive, doc_hit: {d:+.3f} [{lo:+.3f}; {hi:+.3f}]{segno}  {meglio} / {peggio} / {pari}")
    testo = "\n".join(righe_out + confronti + per_tipo + per_doc +
                      ["", "* = IC 95% che non contiene lo 0 (10.000 ricampionamenti bootstrap)."]) + "\n"
    (base / "ablation_jina.txt").write_text(testo, encoding="utf-8")
    (base / "metriche.json").write_text(json.dumps(metriche, indent=2, ensure_ascii=False), encoding="utf-8")
    return testo


def main(argv: list[str]) -> None:
    import shutil

    import torch

    from chunking.config import carica_config
    from chunking.corpus import carica_corpus
    from chunking.late import EncoderLate
    from chunking.tokenizzatore import TokenizzatoreHF
    from retrieval import dati

    cfg = carica_config(RADICE / "config" / "jina_dense.toml")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dimensioni", nargs="+", type=int, default=cfg["dimensioni"])
    ap.add_argument("--l-max", type=int, default=cfg["l_max"], help="token per macro-finestra del late")
    ap.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rifai", action="store_true", help="cancella i ranking delle dimensioni scelte e li rifà")
    args = ap.parse_args(argv)

    cfg_ret = dati.config()
    domande = dati.domande(cfg_ret)
    docs = carica_corpus(RADICE / cfg_ret["ingressi"]["corpus"])
    if not docs:
        raise SystemExit("nessun .md in db/: il corpus serve per i chunk e per il late")
    base = RADICE / cfg["uscita"]
    if args.rifai:
        for n in args.dimensioni:
            for m in ("naive", "late"):
                shutil.rmtree(base / f"{n}__{m}", ignore_errors=True)
    print(f"dispositivo: {args.dispositivo}" + (f" ({torch.cuda.get_device_name()})" if args.dispositivo == "cuda" else ""),
          flush=True)
    tok = TokenizzatoreHF(cfg["modello"])
    enc = EncoderLate(cfg["modello"], args.l_max, cfg["overlap_late"], args.dispositivo)
    chunks_per_dim = {n: esegui_dimensione(n, cfg, docs, domande, tok, enc, args.dispositivo) for n in args.dimensioni}
    print(valuta(cfg, domande, chunks_per_dim, cfg_ret["valutazione"]["soglia_rilevanza"]))


if __name__ == "__main__":
    main(sys.argv[1:])
