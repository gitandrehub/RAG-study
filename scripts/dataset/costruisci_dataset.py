"""Costruisce data/dataset/domande.jsonl e data/dataset/revisione.md dagli output grezzi
in data/dataset/lavoro/ (parte_NN/domande.jsonl, finale/domande.jsonl e
finale/generali.jsonl).

Uso:
    python scripts/dataset/costruisci_dataset.py

Le domande con errori (citazione non trovata o ambigua, regole violate) restano
fuori e sono elencate in data/dataset/lavoro/errori.txt.
"""

import json
import sys
from collections import Counter
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.corpus import carica_corpus  # noqa: E402
from dataset.costruzione import assegna_id, revisione_md, risolvi  # noqa: E402

LAVORO = RADICE / "data" / "dataset" / "lavoro"


def leggi_grezze() -> list[tuple[str, dict]]:
    grezze = []
    for f in sorted(LAVORO.glob("parte_*/domande.jsonl")) + [LAVORO / "finale" / "domande.jsonl", LAVORO / "finale" / "generali.jsonl"]:
        if not f.exists():
            continue
        parte = int(f.parent.name.removeprefix("parte_")) if f.parent.name.startswith("parte_") else None
        for n, riga in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not riga.strip():
                continue
            origine = f"{f.relative_to(LAVORO).as_posix()}:{n}"
            try:
                grezze.append((origine, {**json.loads(riga), "parte": parte}))
            except json.JSONDecodeError as e:
                grezze.append((origine, {"_errore_json": str(e)}))
    return grezze


def main() -> None:
    docs = {d.percorso: d for d in carica_corpus(RADICE / "data" / "corpus")}
    valide, errori = [], []
    for origine, g in leggi_grezze():
        if "_errore_json" in g:
            errori.append(f"{origine}: JSON non valido: {g['_errore_json']}")
            continue
        finale, err = risolvi(g, docs)
        if finale is None:
            errori += [f"{origine}: {e}" for e in err]
        else:
            valide.append(finale)

    domande = assegna_id(valide)
    uscita = RADICE / "data" / "dataset"
    with (uscita / "domande.jsonl").open("w", encoding="utf-8") as f:
        for d in domande:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (uscita / "revisione.md").write_text(revisione_md(domande), encoding="utf-8")
    (LAVORO / "errori.txt").write_text("\n".join(errori) + "\n", encoding="utf-8")

    tipi = Counter(d["tipo"] for d in domande)
    cartelle = Counter(ev["doc"].split("/")[0] for d in domande for g in d["gruppi"] for ev in g)
    n_ev = [sum(len(g) for g in d["gruppi"]) for d in domande]
    print(f"domande valide: {len(domande)} ({dict(tipi)}), errori: {len(errori)}")
    print(f"evidenze per domanda: min {min(n_ev, default=0)}, max {max(n_ev, default=0)}")
    print("evidenze per cartella:", dict(cartelle.most_common()))


if __name__ == "__main__":
    main()
