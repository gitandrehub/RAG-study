"""Converte con Datalab i PDF delle cartelle del corpus in Markdown + immagini + metadata.

Le cartelle vengono convertite una dopo l'altra, nell'ordine di CARTELLE_DEFAULT
(o nell'ordine in cui sono passate da riga di comando).

Per ogni PDF l'output va in una sottocartella accanto al PDF, con lo stesso nome
del file (es. `NN Recap/foundament-deep-learning/`), come fa la CLI `datalab convert`.

Uso:
    python scripts/dataset/converti_pdf.py                  # cartelle di CARTELLE_DEFAULT
    python scripts/dataset/converti_pdf.py "data/corpus/Data ethics"  # solo le cartelle indicate
"""

import sys
from pathlib import Path

from datalab_sdk import ConvertOptions, DatalabClient

RADICE = Path(__file__).resolve().parent.parent.parent
DB = RADICE / "data" / "corpus"
CARTELLE_DEFAULT = [
    DB / "paper",
]
ESCLUDI = "exercises"  # confronto senza maiuscole: gli esercizi non vanno nel corpus


def leggi_api_key(file_env: Path) -> str:
    """Legge `api_ocr` dal .env senza aggiungere python-dotenv come dipendenza."""
    for riga in file_env.read_text(encoding="utf-8").splitlines():
        chiave, _, valore = riga.partition("=")
        if chiave.strip() == "api_ocr":
            return valore.strip().strip('"').strip("'")
    raise SystemExit(f"api_ocr non trovata in {file_env}")


def pdf_da_convertire(cartella: Path) -> list[Path]:
    """PDF della cartella (ricorsivo), esclusi quelli con 'Exercises' nel nome."""
    return sorted(p for p in cartella.rglob("*.pdf") if ESCLUDI not in p.name.lower())


def cartella_output(pdf: Path) -> Path:
    return pdf.parent / pdf.stem


def nome(p: Path) -> str:
    """Percorso da stampare: relativo a db/ quando possibile, così si vede la cartella."""
    try:
        return str(p.resolve().relative_to(DB))
    except ValueError:
        return str(p)


def converti_cartella(
    client: DatalabClient, opzioni: ConvertOptions, cartella: Path, errori: list[str]
) -> None:
    for pdf in pdf_da_convertire(cartella):
        uscita = cartella_output(pdf)
        if (uscita / f"{pdf.stem}.md").exists():
            # Già convertito: non si paga due volte.
            print(f"SALTO   {nome(pdf)} (output già presente)")
            continue

        print(f"CONVERTO {nome(pdf)} ...", flush=True)
        uscita.mkdir(parents=True, exist_ok=True)
        try:
            # save_output toglie il .pdf e scrive <stem>.md, <stem>.metadata.json
            # e le immagini nella cartella di `uscita`.
            risultato = client.convert(pdf, options=opzioni, save_output=uscita / pdf.name)
        except Exception as e:  # un file che fallisce non deve fermare gli altri
            errori.append(f"{nome(pdf)}: {e}")
            print(f"  ERRORE: {e}")
            continue

        if not risultato.success:
            errori.append(f"{nome(pdf)}: {risultato.error}")
            print(f"  ERRORE: {risultato.error}")
            continue
        print(f"  ok, {risultato.page_count} pagine, costo: {risultato.cost_breakdown}")


def main() -> None:
    cartelle = [Path(a) for a in sys.argv[1:]] or CARTELLE_DEFAULT
    mancanti = [c for c in cartelle if not c.is_dir()]
    if mancanti:
        # Meglio fermarsi subito che scoprirlo a metà, dopo aver già pagato.
        raise SystemExit(f"Cartelle non trovate: {', '.join(map(str, mancanti))}")

    client = DatalabClient(api_key=leggi_api_key(RADICE / ".env"))
    # Stesse impostazioni della prova fatta con la CLI (mode fast, solo markdown),
    # così il costo resta quello stimato.
    opzioni = ConvertOptions(mode="fast", output_format="markdown")

    errori: list[str] = []
    for cartella in cartelle:
        print(f"\n=== {nome(cartella)} ===")
        converti_cartella(client, opzioni, cartella, errori)

    if errori:
        print("\nFile non convertiti:")
        for e in errori:
            print(f"  - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
