"""Retrieval ibrido: fonde con RRF i ranking già salvati di più
retriever sullo stesso chunking; per i chunking di [ibrido].somma salva anche
la fusione per somma degli z-score.
Non usa modelli né GPU.

Uso:
    python scripts/retrieval/esegui_ibrido.py

Per ogni chunking di [ibrido].tecniche legge
risultati/retrieval/<chunking>__<retriever>/ranking.jsonl per ogni retriever di
[ibrido].retriever e scrive risultati/retrieval/<chunking>__ibrido/ranking.jsonl
(i primi `top_salvati` della fusione, con il punteggio RRF) e info.json;
per [ibrido].somma anche <chunking>__ibrido_somma/ con la somma degli z-score.
I ranking di partenza hanno i primi 100 chunk: un chunk oltre il 100° di una
lista non prende nulla da quella lista.
"""

import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from retrieval import dati  # noqa: E402
from retrieval.ibrido import fondi_score, rrf  # noqa: E402


def _leggi_righe(cartella: Path) -> dict[str, dict]:
    f = cartella / "ranking.jsonl"
    if not f.exists():
        raise SystemExit(f"manca il ranking: {f}")
    righe = [json.loads(r) for r in f.read_text(encoding="utf-8").splitlines() if r.strip()]
    return {r["id"]: r for r in righe}


def _leggi(cartella: Path) -> dict[str, list[int]]:
    return {id_: r["chunk"] for id_, r in _leggi_righe(cartella).items()}


def _stesse_domande(cartelle: list[Path], ranking: list[dict]) -> list[str]:
    """Domande del primo ranking; errore se un altro ranking ne ha di diverse."""
    domande = list(ranking[0])
    for c, r in zip(cartelle[1:], ranking[1:]):
        if set(r) != set(domande):
            diverse = sorted(set(r) ^ set(domande))
            raise ValueError(f"{cartelle[0].name} e {c.name} hanno domande diverse: {', '.join(diverse)}")
    return domande


def fondi(cartelle: list[Path], k_rrf: int, top: int) -> list[dict]:
    """Una riga per domanda, nell'ordine del primo ranking. Le cartelle devono
    essere dello stesso chunking: gli id dei chunk sono posizioni in chunks.jsonl."""
    ranking = [_leggi(c) for c in cartelle]
    domande = _stesse_domande(cartelle, ranking)
    righe = []
    for id_ in domande:
        fusi = rrf([r[id_] for r in ranking], k_rrf, top)
        righe.append({"id": id_, "chunk": [i for i, _ in fusi], "punteggi": [round(p, 6) for _, p in fusi]})
    return righe


def fondi_somma(cartelle: list[Path], top: int) -> list[dict]:
    """Come `fondi`, ma con la somma degli z-score dei punteggi salvati
    (retrieval.ibrido.fondi_score, modo "somma"); primi `top` per domanda."""
    ranking = [_leggi_righe(c) for c in cartelle]
    domande = _stesse_domande(cartelle, ranking)
    righe = []
    for id_ in domande:
        fusi = fondi_score([(r[id_]["chunk"], r[id_]["punteggi"]) for r in ranking], "somma")[:top]
        righe.append({"id": id_, "chunk": [i for i, _ in fusi], "punteggi": [round(p, 6) for _, p in fusi]})
    return righe


def _scrivi(uscita: Path, righe: list[dict], info: dict) -> None:
    uscita.mkdir(parents=True, exist_ok=True)
    with (uscita / "ranking.jsonl").open("w", encoding="utf-8") as f:
        for r in righe:
            f.write(json.dumps(r) + "\n")
    (uscita / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    cfg = dati.config()
    ib = cfg["ibrido"]
    base = RADICE / cfg["uscita"]["cartella"]
    top = cfg["valutazione"]["top_salvati"]
    for tecnica in ib["tecniche"]:
        fonti = [base / f"{tecnica}__{r}" for r in ib["retriever"]]
        righe = fondi(fonti, ib["k_rrf"], top)
        info = {"chunking": tecnica, "retriever": "ibrido", "fonti": [c.name for c in fonti],
                "k_rrf": ib["k_rrf"], "top_salvati": top, "n_domande": len(righe),
                "n_chunk": len(dati.chunks(cfg, tecnica))}
        _scrivi(base / f"{tecnica}__ibrido", righe, info)
        print(f"{tecnica} x ibrido: {len(righe)} domande, fonti {', '.join(info['fonti'])}")
    for tecnica in ib.get("somma", []):
        fonti = [base / f"{tecnica}__{r}" for r in ib["retriever"]]
        righe = fondi_somma(fonti, top)
        info = {"chunking": tecnica, "retriever": "ibrido_somma", "fonti": [c.name for c in fonti],
                "fusione": "somma degli z-score per domanda (piano 05, task 6)", "top_salvati": top,
                "n_domande": len(righe), "n_chunk": len(dati.chunks(cfg, tecnica))}
        _scrivi(base / f"{tecnica}__ibrido_somma", righe, info)
        print(f"{tecnica} x ibrido_somma: {len(righe)} domande, fonti {', '.join(info['fonti'])}")


if __name__ == "__main__":
    main()
