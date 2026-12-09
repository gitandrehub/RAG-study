"""Dalle domande grezze degli agenti (citazioni) al dataset finale (posizioni).

Ogni regola violata diventa un errore leggibile: le domande non valide non
entrano nel dataset e vanno corrette a mano, mai indovinate."""

from chunking.tipi import Documento
from dataset.citazioni import trova_citazione

TIPI = ("specifica", "sparsa", "generale_lunga", "generale_breve")
# Tipi con un solo gruppo di evidenze (tutti i passaggi con la risposta).
UN_GRUPPO = ("specifica", "generale_lunga", "generale_breve")
# Prefisso degli id per tipo.
PREFISSI = {"specifica": "S", "sparsa": "P", "generale_lunga": "G", "generale_breve": "B"}
# Le domande generali devono restare brevi (richiesta dell'utente: 7-8 parole al massimo).
MAX_PAROLE_GENERALI = 8


def _risolvi_evidenza(ev: dict, docs: dict[str, Documento], errori: list[str]) -> dict | None:
    doc = docs.get(ev.get("doc", ""))
    if doc is None:
        errori.append(f"documento inesistente: {ev.get('doc')!r}")
        return None
    span = trova_citazione(doc.testo, ev.get("citazione", ""))
    if not span:
        errori.append(f"citazione non trovata in {doc.percorso}: {ev.get('citazione', '')[:80]!r}")
        return None
    if len(span) > 1:
        errori.append(f"citazione ambigua ({len(span)} occorrenze) in {doc.percorso}: {ev['citazione'][:80]!r}")
        return None
    inizio, fine = span[0]
    return {"doc": doc.percorso, "inizio": inizio, "fine": fine, "testo": doc.testo[inizio:fine]}


def risolvi(grezza: dict, docs: dict[str, Documento]) -> tuple[dict | None, list[str]]:
    """Domanda finale (senza id) e lista degli errori; None se c'è almeno un errore."""
    errori: list[str] = []
    tipo, domanda = grezza.get("tipo"), (grezza.get("domanda") or "").strip()
    gruppi_grezzi = grezza.get("gruppi") or []
    if not domanda:
        errori.append("domanda vuota")
    if tipo not in TIPI:
        errori.append(f"tipo non valido: {tipo!r}")
    if not gruppi_grezzi or any(not g for g in gruppi_grezzi):
        errori.append("gruppi assenti o vuoti")

    gruppi = [[_risolvi_evidenza(ev, docs, errori) for ev in g] for g in gruppi_grezzi]

    if tipo in UN_GRUPPO and len(gruppi_grezzi) != 1:
        errori.append(f"una domanda {tipo} ha un solo gruppo, trovati {len(gruppi_grezzi)}")
    if tipo in ("generale_lunga", "generale_breve") and len(domanda.split()) > MAX_PAROLE_GENERALI:
        errori.append(f"domanda generale di {len(domanda.split())} parole, massimo {MAX_PAROLE_GENERALI}")
    if tipo == "sparsa":
        if len(gruppi_grezzi) < 2:
            errori.append("una sparsa ha almeno 2 gruppi")
        visti: set[str] = set()
        for g in gruppi_grezzi:
            doc_gruppo = {ev.get("doc") for ev in g}
            if doc_gruppo & visti:
                errori.append("sparsa con due gruppi nello stesso documento")
            visti |= doc_gruppo

    if errori:
        return None, [f"[{domanda[:70]!r}] {e}" for e in errori]
    return {"tipo": tipo, "domanda": domanda, "gruppi": gruppi, "parte": grezza.get("parte")}, []


def assegna_id(domande: list[dict]) -> list[dict]:
    """S001… per le specifiche, P001… per le sparse, G001… per le generali lunghe e
    B001… per le generali brevi, in ordine di parte (le domande della passata
    finale non hanno parte e vanno in fondo)."""
    ordinate = sorted(domande, key=lambda d: (d.get("parte") is None, d.get("parte") or 0))
    contatori = dict.fromkeys(PREFISSI, 0)
    risultato = []
    for d in ordinate:
        contatori[d["tipo"]] += 1
        risultato.append({"id": f"{PREFISSI[d['tipo']]}{contatori[d['tipo']]:03d}", **d})
    return risultato


def revisione_md(domande: list[dict]) -> str:
    """File per la revisione umana: domanda, evidenze per gruppo e riga dell'esito."""
    out = [
        "# Revisione del dataset di domande (piano 02)",
        "",
        "Per ogni domanda metti una `x` in una casella dell'esito e, se serve, una nota.",
        "Controlla: la domanda è chiara e in buon inglese? Le evidenze bastano per rispondere?",
        "Manca qualche passaggio che contiene la risposta? (specifiche: vanno messi tutti)",
        "",
    ]
    for d in domande:
        out += [f"## {d['id']} — {d['tipo']}", "", f"**Domanda:** {d['domanda']}", ""]
        for i, gruppo in enumerate(d["gruppi"], 1):
            if len(d["gruppi"]) > 1:
                out.append(f"**Gruppo {i}**")
                out.append("")
            for ev in gruppo:
                citazione = "\n".join("> " + riga for riga in ev["testo"].splitlines())
                out += [f"`{ev['doc']}` (caratteri {ev['inizio']}–{ev['fine']})", "", citazione, ""]
        out += ["Esito: [ ] ok  [ ] da correggere  [ ] scarta  — Note:", "", "---", ""]
    return "\n".join(out)
