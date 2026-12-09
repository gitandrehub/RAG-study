"""Unisce due ablation: quella completa di tutti i chunking e quella dei
soli chunking nuovi, girate in sessioni diverse di Colab.

Uso:
    python scripts/retrieval/unisci_ablation.py VECCHIA NUOVA USCITA

Prende intestazione e note dalla NUOVA (il codice più recente le scrive per
tutti i chunking), mette le righe della VECCHIA prima di quelle della NUOVA
nelle tabelle delle sezioni 1 e 2 e riallinea le colonne. I blocchi della
sezione 3 si accodano. Nella VECCHIA "late" diventa "late (paper)", come
nell'ablation scritta dal codice attuale.
"""

import re
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))

from retrieval.valuta_retrieval import _tabella  # noqa: E402

SEP = "=" * 100
_SEZIONE = re.compile(rf"^{SEP}\n(.+)\n{SEP}\n", re.M)


def _sezioni(testo: str) -> tuple[str, dict[str, str]]:
    """Intestazione e sezioni per titolo."""
    parti = _SEZIONE.split(testo)
    return parti[0], {titolo: corpo for titolo, corpo in zip(parti[1::2], parti[2::2])}


def _rinomina_late(testo: str) -> str:
    testo = re.sub(r"^late × ", "late (paper) × ", testo, flags=re.M)
    return re.sub(r"^# late × ", "# late (paper) × ", testo, flags=re.M)


def _righe(tabella: str) -> tuple[list[str], list[list[str]]]:
    linee = [l for l in tabella.strip("\n").splitlines() if l.strip()]
    celle = lambda l: [c.strip() for c in l.split("|")]  # noqa: E731
    return celle(linee[0]), [celle(l) for l in linee[2:]]


def _unisci_tabelle(a: str, b: str) -> str:
    int_a, righe_a = _righe(a)
    int_b, righe_b = _righe(b)
    if int_a != int_b:
        raise ValueError(f"colonne diverse: {int_a} / {int_b}")
    doppie = {r[0] for r in righe_a} & {r[0] for r in righe_b}
    if doppie:
        raise ValueError(f"combinazioni in entrambe le ablation: {', '.join(sorted(doppie))}")
    return _tabella(int_a, righe_a + righe_b)


def _sottotabelle(corpo: str) -> list[tuple[str, str]]:
    """Sezione 2: coppie (titolo "--- metrica ---", tabella)."""
    parti = re.split(r"^(--- .+ ---)$", corpo, flags=re.M)
    return list(zip(parti[1::2], parti[2::2]))


def unisci(vecchia: str, nuova: str) -> str:
    _, sv = _sezioni(_rinomina_late(vecchia))
    intestazione, sn = _sezioni(nuova)
    t1, t2, t3 = "1. RIEPILOGO PER COMBINAZIONE (tutte le domande)", \
        "2. RIEPILOGO PER CATEGORIA (media ± deviazione standard)", "3. DETTAGLIO PER COMBINAZIONE"
    s2v, s2n = _sottotabelle(sv[t2]), _sottotabelle(sn[t2])
    if [t for t, _ in s2v] != [t for t, _ in s2n]:
        raise ValueError("metriche diverse nella sezione 2")
    sez2 = "\n\n".join(f"{t}\n{_unisci_tabelle(a, b)}" for (t, a), (_, b) in zip(s2v, s2n))
    out = [intestazione.rstrip("\n"), "",
           SEP, t1, SEP, "", _unisci_tabelle(sv[t1], sn[t1]), "",
           SEP, t2, SEP, "", sez2, "",
           SEP, t3, SEP, "", sv[t3].strip("\n"), "", sn[t3].strip("\n"), "",
           SEP, "NOTE", SEP, sn["NOTE"].strip("\n"), ""]
    return "\n".join(out)


def main(argv: list[str]) -> None:
    vecchia, nuova, uscita = (Path(a) for a in argv)
    testo = unisci(vecchia.read_text(encoding="utf-8"), nuova.read_text(encoding="utf-8"))
    uscita.write_text(testo, encoding="utf-8")
    print(testo.split(f"{SEP}\n2. RIEPILOGO")[0])


if __name__ == "__main__":
    main(sys.argv[1:])
