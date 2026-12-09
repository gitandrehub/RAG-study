"""Produce i chunk di ogni tecnica di chunking in risultati/chunking/<tecnica>/.

Uso:
    python scripts/chunking/esegui_chunking.py                 # tutte le tecniche
    python scripts/chunking/esegui_chunking.py fixed late      # solo quelle indicate

Una tecnica con l'output già presente viene saltata: per rifarla si cancella
la sua cartella. `late` riusa i confini di `fixed`.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.archivio import leggi_chunks, salva_chunks  # noqa: E402
from chunking.config import carica_config  # noqa: E402
from chunking.corpus import carica_corpus  # noqa: E402
from chunking.fixed import chunk_fixed  # noqa: E402
from chunking.semantic import chunk_semantic  # noqa: E402
from chunking.tipi import Chunk, Documento  # noqa: E402
from chunking.tokenizzatore import TokenizzatoreHF, token_nello_span  # noqa: E402

TECNICHE = ["fixed", "semantic_minilm", "semantic_e5", "semantic_sent2vec", "late", "fixed_450", "fixed_300", "fixed_400", "fixed_256", "fixed_128"]


def picco_memoria_mb() -> int | None:
    try:
        import psutil

        info = psutil.Process(os.getpid()).memory_info()
        return getattr(info, "peak_wset", info.rss) // 2**20
    except ImportError:
        return None


def conta_token(docs: list[Documento], chunks: list[Chunk], tok: TokenizzatoreHF) -> list[int]:
    offsets = {d.percorso: tok.offsets(d.testo) for d in docs}
    return [token_nello_span(offsets[c.doc], c.inizio, c.fine) for c in chunks]


def embedder_semantic(nome: str, cfg: dict):
    """Embedder del modello `nome` del semantic, o None con il motivo per saltarlo."""
    m = cfg["semantic"]["modelli"][nome]
    if m["tipo"] == "sentence-transformers":
        from chunking.embedder import EmbedderST

        return EmbedderST(m["nome"], prefisso=m["prefisso"]), None
    if m["tipo"] == "sent2vec":
        if not m.get("percorso"):
            return None, "modello Sent2Vec non configurato (piano 01, task 5)"
        try:
            from chunking.embedder import EmbedderSent2Vec  # type: ignore[attr-defined]
        except ImportError as e:
            return None, f"Sent2Vec non disponibile: {e}"
        return EmbedderSent2Vec(Path(m["percorso"])), None
    raise ValueError(f"tipo sconosciuto: {m['tipo']}")


def esegui(tecnica: str, docs: list[Documento], cfg: dict, tok: TokenizzatoreHF, uscita: Path) -> None:
    cartella = uscita / tecnica
    if (cartella / "chunks.jsonl").exists():
        print(f"SALTO   {tecnica} (output già presente)")
        return
    print(f"ESEGUO  {tecnica} ...", flush=True)
    t0 = time.perf_counter()
    info: dict = {"tecnica": tecnica, "n_documenti": len(docs)}
    embedding = None

    if tecnica in ("fixed", "fixed_450", "fixed_300", "fixed_400", "fixed_256", "fixed_128"):  # stesso chunker, dimensione diversa (piano 04)
        f = cfg[tecnica]
        chunks = [c for d in docs for c in chunk_fixed(d, tok, f["dimensione"], f["overlap"])]
        info["parametri"] = {**f, "tokenizer": cfg["tokenizer"]["nome"]}
    elif tecnica.startswith("semantic_"):
        nome = tecnica.removeprefix("semantic_")
        emb, motivo = embedder_semantic(nome, cfg)
        if emb is None:
            print(f"SALTO   {tecnica}: {motivo}")
            return
        p = cfg["semantic"]["percentile"]
        chunks = [c for d in docs for c in chunk_semantic(d, emb, p)]
        info["parametri"] = {"percentile": p, **cfg["semantic"]["modelli"][nome]}
    elif tecnica == "late":
        from chunking.late import EncoderLate, embedding_late

        if not (uscita / "fixed" / "chunks.jsonl").exists():
            esegui("fixed", docs, cfg, tok, uscita)
        chunks, _ = leggi_chunks(uscita / "fixed" / "chunks.jsonl")
        l = cfg["late"]
        enc = EncoderLate(l["nome"], l["l_max"], l["overlap"])
        per_doc: dict[str, list[Chunk]] = {}
        for c in chunks:
            per_doc.setdefault(c.doc, []).append(c)
        parti = []
        for i, d in enumerate(docs, 1):
            parti.append(embedding_late(d, per_doc.get(d.percorso, []), enc))
            print(f"  late {i}/{len(docs)} {d.percorso}", flush=True)
        embedding = np.concatenate([p for p in parti if len(p)])
        info["parametri"] = {**l, "confini": "fixed"}
    else:
        raise ValueError(f"tecnica sconosciuta: {tecnica}")

    info["durata_s"] = round(time.perf_counter() - t0, 1)
    info["n_chunk"] = len(chunks)
    info["picco_memoria_mb"] = picco_memoria_mb()
    salva_chunks(cartella / "chunks.jsonl", chunks, conta_token(docs, chunks, tok))
    if embedding is not None:
        np.save(cartella / "embedding.npy", embedding.astype(np.float32))
    (cartella / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ok, {len(chunks)} chunk in {info['durata_s']} s", flush=True)


def main(argv: list[str]) -> None:
    cfg = carica_config(RADICE / "config" / "chunking.toml")
    tecniche = argv or TECNICHE
    for t in tecniche:
        if t not in TECNICHE:
            raise SystemExit(f"tecnica sconosciuta: {t} (valide: {', '.join(TECNICHE)})")
    docs = carica_corpus(RADICE / cfg["corpus"]["radice"], cfg["corpus"]["pattern"])
    tok = TokenizzatoreHF(cfg["tokenizer"]["nome"])
    uscita = RADICE / cfg["uscita"]["cartella"]
    for t in tecniche:
        esegui(t, docs, cfg, tok, uscita)


if __name__ == "__main__":
    main(sys.argv[1:])
