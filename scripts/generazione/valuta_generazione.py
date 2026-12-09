"""Similarità tra risposte dei modelli e risposte di riferimento.

Uso:
    python scripts/generazione/valuta_generazione.py                                   # cartella di config/generazione.toml
    python scripts/generazione/valuta_generazione.py --uscita risultati/generazione    # un altro giro

Embedding denso jina-embeddings-v2-small-en (CPU). Scrive
risultati/generazione/similarita.txt (tabella) e similarita.json (anche il coseno per domanda).
"""

import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

MODELLO_EMBEDDING = "jinaai/jina-embeddings-v2-small-en"
TIPI = ["specifica", "sparsa", "generale_lunga", "generale_breve", "totale"]


def _righe(percorso: Path) -> list[dict]:
    return [json.loads(r) for r in percorso.read_text(encoding="utf-8").splitlines() if r.strip()]


def _cella(b: dict | None) -> str:
    if not b or b["score"] is None:
        return "—"
    risp = "—" if b["score_risposte"] is None else f"{b['score_risposte']:.3f}"
    return f"{b['score']:.3f} ({risp}, ast {b['astenuti']})"


def main() -> None:
    from chunking.embedder import EmbedderST
    from generazione.contesto import config
    from generazione.similarita import aggrega, pavimento, pulisci, punteggi

    import argparse

    cfg = config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--uscita", default=cfg["uscita"], help="cartella con <modello>/risposte.jsonl")
    uscita = RADICE / ap.parse_args().uscita
    domande = _righe(RADICE / "data" / "dataset" / "domande.jsonl")
    tipi = {d["id"]: d["tipo"] for d in domande}
    rif = {r["id"]: r["risposta"] for r in _righe(RADICE / "data" / "dataset" / "risposte.jsonl")}
    emb = EmbedderST(MODELLO_EMBEDDING, trust_remote_code=True, budget_token=8192)

    tok = emb._modello.tokenizer
    conta = lambda testi: round(sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in testi) / len(testi), 1)  # noqa: E731
    risultati: dict = {"embedding": MODELLO_EMBEDDING, "pavimento": pavimento(list(rif.values()), emb),
                       "token_riferimento": conta(list(rif.values())), "modelli": {}}
    for nome in cfg["modelli"]:
        f = uscita / nome / "risposte.jsonl"
        if not f.exists():
            continue
        righe_modello = _righe(f)
        punti = punteggi(righe_modello, rif, emb)
        # lunghezza delle sole risposte date, senza citazioni, con lo stesso tokenizer per tutti i modelli
        date = [pulisci(r["risposta"]) for r in righe_modello if not r["astenuto"] and not r["errore"]]
        risultati["modelli"][nome] = {"gruppo": cfg["modello"][nome]["gruppo"], "token_risposta": conta(date),
                                      "aggregati": aggrega(punti, tipi), "per_domanda": punti}

    righe = [
        f"Similarità coseno risposta ↔ riferimento ({MODELLO_EMBEDDING}), 75 domande",
        "Cella: score con astensione = 0 (score sulle sole risposte, astenuti)",
        f"Pavimento (coseno medio tra riferimenti di domande diverse): {risultati['pavimento']:.3f}",
        f"Token medi delle risposte di riferimento (tokenizer jina): {risultati['token_riferimento']}",
        "",
        " | ".join(["modello", "gruppo"] + TIPI + ["IC 95% totale", "token risposta"]),
    ]
    for nome, m in risultati["modelli"].items():
        a = m["aggregati"]
        lo, hi = a["totale"]["ic95"]
        righe.append(" | ".join([nome, m["gruppo"]] + [_cella(a.get(t)) for t in TIPI] + [f"[{lo:.3f}, {hi:.3f}]", str(m["token_risposta"])]))
    testo = "\n".join(righe) + "\n"
    (uscita / "similarita.txt").write_text(testo, encoding="utf-8")
    (uscita / "similarita.json").write_text(json.dumps(risultati, indent=2, ensure_ascii=False), encoding="utf-8")
    print(testo)


if __name__ == "__main__":
    main()
