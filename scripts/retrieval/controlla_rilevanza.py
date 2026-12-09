"""Chunk rilevanti per domanda e domande non trovabili, per ogni chunking.

Uso:
    python scripts/retrieval/controlla_rilevanza.py

Scrive risultati/retrieval/rilevanza.txt.
"""

import statistics
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from retrieval import dati  # noqa: E402
from retrieval.rilevanza import IndiceChunk, rilevanza_domanda  # noqa: E402


def main() -> None:
    cfg = dati.config()
    domande = dati.domande(cfg)
    soglia = cfg["valutazione"]["soglia_rilevanza"]
    out = [f"CHUNK RILEVANTI PER DOMANDA (soglia {soglia})", ""]
    for tecnica in cfg["chunking"]["tecniche"]:
        indice = IndiceChunk(dati.chunks(cfg, tecnica))
        n_ril, evidenze_vuote, non_trovabili = [], [], []
        for d in domande:
            per_ev, unione = rilevanza_domanda(d, indice, soglia)
            n_ril.append(len(unione))
            evidenze_vuote += [f"{d['id']}#{i + 1}" for i, r in enumerate(per_ev) if not r]
            if not unione:
                non_trovabili.append(d["id"])
        out.append(f"{tecnica}: {len(indice.chunks)} chunk | rilevanti per domanda min {min(n_ril)}, "
                   f"media {statistics.fmean(n_ril):.2f}, max {max(n_ril)}")
        out.append(f"  evidenze senza chunk rilevanti: {len(evidenze_vuote)} {evidenze_vuote}")
        out.append(f"  domande non trovabili: {len(non_trovabili)} {non_trovabili}")
    testo = "\n".join(out) + "\n"
    uscita = RADICE / cfg["uscita"]["cartella"]
    uscita.mkdir(parents=True, exist_ok=True)
    (uscita / "rilevanza.txt").write_text(testo, encoding="utf-8")
    print(testo)


if __name__ == "__main__":
    main()
