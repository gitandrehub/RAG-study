"""Controlla l'output di un sotto-agente: domande specifiche e schede di una parte.

Uso:
    python scripts/dataset/controlla_parte.py 3      # controlla data/dataset/lavoro/parte_03/

Stampa OK oppure l'elenco degli errori da correggere (citazioni non trovate o
ambigue, numero di domande sbagliato, documenti senza scheda).
"""

import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.corpus import carica_corpus  # noqa: E402
from dataset.citazioni import trova_citazione  # noqa: E402
from dataset.costruzione import risolvi  # noqa: E402


def righe_json(f: Path, errori: list[str]) -> list[dict]:
    if not f.exists():
        errori.append(f"manca il file {f.name}")
        return []
    oggetti = []
    for n, riga in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if riga.strip():
            try:
                oggetti.append(json.loads(riga))
            except json.JSONDecodeError as e:
                errori.append(f"{f.name}:{n}: JSON non valido ({e})")
    return oggetti


def main(indice: int) -> None:
    parte = next(p for p in json.loads((RADICE / "data/dataset/lavoro/parti.json").read_text(encoding="utf-8"))
                 if p["indice"] == indice)
    cartella = RADICE / "data" / "dataset" / "lavoro" / f"parte_{indice:02d}"
    docs = {d.percorso: d for d in carica_corpus(RADICE / "data" / "corpus")}
    errori: list[str] = []

    domande = righe_json(cartella / "domande.jsonl", errori)
    for n, g in enumerate(domande, 1):
        if g.get("tipo") != "specifica":
            errori.append(f"domande.jsonl:{n}: tipo deve essere 'specifica'")
        _, err = risolvi(g, docs)
        errori += [f"domande.jsonl:{n}: {e}" for e in err]
    if len(domande) != parte["n_domande"]:
        errori.append(f"servono {parte['n_domande']} domande, trovate {len(domande)}")

    schede = righe_json(cartella / "schede.jsonl", errori)
    coperti = {s.get("doc") for s in schede}
    for d in parte["documenti"]:
        if d not in coperti:
            errori.append(f"schede.jsonl: manca la scheda di {d!r}")
    for n, s in enumerate(schede, 1):
        doc = docs.get(s.get("doc", ""))
        if doc is None:
            errori.append(f"schede.jsonl:{n}: documento inesistente {s.get('doc')!r}")
            continue
        for a in s.get("argomenti", []):
            for c in a.get("citazioni", []):
                k = len(trova_citazione(doc.testo, c))
                if k != 1:
                    stato = "non trovata" if k == 0 else f"ambigua ({k} occorrenze)"
                    errori.append(f"schede.jsonl:{n}: citazione {stato} in {doc.percorso}: {c[:80]!r}")

    if errori:
        print(f"{len(errori)} ERRORI:")
        print("\n".join(errori))
    else:
        print(f"OK: {len(domande)} domande, {len(schede)} schede")


if __name__ == "__main__":
    main(int(sys.argv[1]))
