"""Confronta tre embedding model sulla similarità risposta-riferimento.

Uso:
    python scripts/generazione/confronta_embedding_risposte.py
    python scripts/generazione/confronta_embedding_risposte.py --uscita risultati/generazione_90

Scrive confronto_embedding.json e confronto_embedding.txt nella cartella scelta.
"""

import argparse
import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

MODELLO_GENERATIVO = "inkling_2_mini"
USCITA_DEFAULT = "risultati/confronto_inkling/nemotron_top5"
MODELLI_EMBEDDING = {
    "jina": ("jinaai/jina-embeddings-v2-small-en", True, 8192),
    # SBERT indica una famiglia/metodo; qui usiamo il modello classico all-mpnet-base-v2.
    "sbert_mpnet": ("sentence-transformers/all-mpnet-base-v2", False, 512),
    "all_minilm": ("sentence-transformers/all-MiniLM-L6-v2", False, 256),
}
TIPI = ["specifica", "sparsa", "generale_lunga", "generale_breve", "totale"]


def _righe(percorso: Path) -> list[dict]:
    return [json.loads(r) for r in percorso.read_text(encoding="utf-8").splitlines() if r.strip()]


def main() -> None:
    from chunking.embedder import EmbedderST
    from generazione.similarita import aggrega, pavimento, punteggi

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uscita", default=USCITA_DEFAULT, help="cartella con le risposte di Inkling")
    args = ap.parse_args()
    uscita = RADICE / args.uscita
    domande = _righe(RADICE / "data" / "dataset" / "domande.jsonl")
    tipi = {d["id"]: d["tipo"] for d in domande}
    riferimenti = {r["id"]: r["risposta"] for r in _righe(RADICE / "data" / "dataset" / "risposte.jsonl")}
    file_risposte = uscita / MODELLO_GENERATIVO / "risposte.jsonl"
    if not file_risposte.exists():
        raise FileNotFoundError(f"Risposte di Inkling non trovate: {file_risposte}")
    risposte = {MODELLO_GENERATIVO: _righe(file_risposte)}

    risultato = {"dataset": str(args.uscita), "embedding_models": {}, "generazione_models": list(risposte)}
    righe_testo = [
        "Similarità coseno risposta generata ↔ risposta di riferimento",
        "Modelli embedding: Jina v2 small en, SBERT all-mpnet-base-v2, all-MiniLM-L6-v2",
        "Nota: il punteggio è una proxy semantica, non una misura oggettiva di correttezza.",
        "",
        " | ".join(["embedding", "modello generativo"] + TIPI),
    ]

    for nome_emb, (id_emb, remote, budget) in MODELLI_EMBEDDING.items():
        print(f"Carico {nome_emb}: {id_emb}")
        embedder = EmbedderST(id_emb, trust_remote_code=remote, budget_token=budget)
        parte = {"id": id_emb, "pavimento": pavimento(list(riferimenti.values()), embedder), "modelli": {}}
        for nome_gen, righe in risposte.items():
            punti = punteggi(righe, riferimenti, embedder)
            agg = aggrega(punti, tipi)
            parte["modelli"][nome_gen] = {"aggregati": agg, "per_domanda": punti}
            celle = [f"{agg[t]['score']:.3f}" if agg.get(t, {}).get("score") is not None else "—" for t in TIPI]
            righe_testo.append(" | ".join([nome_emb, nome_gen] + celle))
        risultato["embedding_models"][nome_emb] = parte
        del embedder

    (uscita / "confronto_embedding.json").write_text(json.dumps(risultato, indent=2, ensure_ascii=False), encoding="utf-8")
    (uscita / "confronto_embedding.txt").write_text("\n".join(righe_testo) + "\n", encoding="utf-8")
    print("\n".join(righe_testo))


if __name__ == "__main__":
    main()
