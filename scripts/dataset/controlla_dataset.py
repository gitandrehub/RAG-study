"""Controlli sul dataset finale prima della revisione:
domande quasi duplicate e domande che riprendono troppe parole delle evidenze.

Uso:
    python scripts/dataset/controlla_dataset.py

Scrive data/dataset/lavoro/controlli.txt.
"""

import json
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from chunking.config import carica_config  # noqa: E402
from chunking.embedder import EmbedderST  # noqa: E402
from dataset.controlli import controlla_sovrapposizione, quasi_duplicati, sovrapposizione_lessicale  # noqa: E402

SOGLIA_DUPLICATI = 0.9
SOGLIA_SOVRAPPOSIZIONE = 0.6


def main() -> None:
    righe = (RADICE / "data" / "dataset" / "domande.jsonl").read_text(encoding="utf-8").splitlines()
    domande = [json.loads(r) for r in righe if r.strip()]
    out = []

    giudice = carica_config(RADICE / "config" / "chunking.toml")["giudice"]["nome"]
    emb = EmbedderST(giudice, trust_remote_code=True).encode([d["domanda"] for d in domande])
    coppie = quasi_duplicati(emb, SOGLIA_DUPLICATI)
    out.append(f"QUASI DUPLICATI (coseno > {SOGLIA_DUPLICATI}, {giudice}): {len(coppie)}")
    for i, j, s in coppie:
        out.append(f"  {domande[i]['id']} ~ {domande[j]['id']} ({s:.3f})")
        out.append(f"    {domande[i]['domanda']}\n    {domande[j]['domanda']}")

    alte = []
    for d in domande:
        if not controlla_sovrapposizione(d["tipo"]):
            continue
        testi = [ev["testo"] for g in d["gruppi"] for ev in g]
        s = sovrapposizione_lessicale(d["domanda"], testi)
        if s > SOGLIA_SOVRAPPOSIZIONE:
            alte.append((s, d))
    out.append(f"\nSOVRAPPOSIZIONE LESSICALE > {SOGLIA_SOVRAPPOSIZIONE}: {len(alte)}")
    for s, d in sorted(alte, key=lambda x: -x[0]):
        out.append(f"  {d['id']} ({s:.2f}): {d['domanda']}")

    testo = "\n".join(out) + "\n"
    (RADICE / "data" / "dataset" / "lavoro" / "controlli.txt").write_text(testo, encoding="utf-8")
    print(testo)


if __name__ == "__main__":
    main()
