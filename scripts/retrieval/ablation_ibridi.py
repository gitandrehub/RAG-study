"""Ablation degli ibridi su un chunking contestuale: BM25, ColBERT, ibrido RRF, ibrido per score e per somma.

Uso:
    python scripts/retrieval/ablation_ibridi.py                              # contextual
    python scripts/retrieval/ablation_ibridi.py --chunking contextual_400    # una variante

Legge i ranking di risultati/retrieval/<chunking>__{bm25,colbert,ibrido}/ranking.jsonl,
costruisce l'ibrido per score (z-score per domanda, massimo dei due) e quello per
somma (z-score per domanda, somma dei due) e scrive
risultati/retrieval/hybrid_ablation.txt (per contextual; hybrid_ablation__<chunking>.txt
per le varianti) e risultati/retrieval/grafici/rilevanti_top5_<chunking>.png.
"""
import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RADICE / "scripts"))
from retrieval import dati  # noqa: E402
from retrieval.ibrido import fondi_score  # noqa: E402
from retrieval.rilevanza import IndiceChunk, rilevanza_domanda  # noqa: E402
from retrieval.valutazione import METRICHE, TIPI, aggrega, valuta_domande  # noqa: E402
from retrieval.valuta_retrieval import NOMI, _md, _tabella  # noqa: E402

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--chunking", default="contextual", help="chunking contestuale (contextual, contextual_400, ...)")
CH = _ap.parse_args().chunking
cfg = dati.config()
if dati.contestuale(cfg, CH) is None:
    raise SystemExit(f"--chunking deve essere contextual o una sua variante, non {CH!r}")
BASE_CH = dati.contestuale(cfg, CH)["base"]
FIN = tomllib.loads((RADICE / "config" / "chunking.toml").read_text(encoding="utf-8"))[BASE_CH]
k, soglia, k_rrf = cfg["valutazione"]["k"], cfg["valutazione"]["soglia_rilevanza"], cfg["ibrido"]["k_rrf"]
domande = dati.domande(cfg)
indice = IndiceChunk(dati.chunks(cfg, CH))
base = RADICE / cfg["uscita"]["cartella"]
N_BOOT = 10_000


def leggi(nome: str) -> dict[str, dict]:
    """Ranking salvato di <chunking> × <nome>, indicizzato per id di domanda."""
    return {x["id"]: x for x in map(json.loads, (base / f"{CH}__{nome}" / "ranking.jsonl").read_text(encoding="utf-8").splitlines())}


B, C, H = leggi("bm25"), leggi("colbert"), leggi("ibrido")
assert set(B) == set(C) == set(H) == {d["id"] for d in domande}


def ibrido_z(modo: str) -> dict[str, list[int]]:
    """Ranking di retrieval.ibrido.fondi_score per ogni domanda: "max" (task 5) o "somma" (task 6)."""
    return {q: [c for c, _ in fondi_score([(B[q]["chunk"], B[q]["punteggi"]), (C[q]["chunk"], C[q]["punteggi"])], modo)]
            for q in B}


def ibrido_minmax() -> dict[str, list[int]]:
    """Variante del task 5 con normalizzazione min-max al posto dello z-score (solo per le note)."""
    out = {}
    for q in B:
        s: dict[int, float] = {}
        for R in (B, C):
            p = np.asarray(R[q]["punteggi"], float)
            for ch, v in zip(R[q]["chunk"], (p - p.min()) / (p.max() - p.min())):
                s[ch] = max(s.get(ch, -np.inf), v)
        out[q] = sorted(s, key=lambda ch: (-s[ch], ch))
    return out


COMB = [("bm25", f"{CH} × bm25"), ("colbert", f"{CH} × colbert"),
        ("rrf", f"{CH} × ibrido RRF"), ("score", f"{CH} × ibrido score (z)"),
        ("somma", f"{CH} × ibrido somma (z)")]
rank = {"bm25": {q: B[q]["chunk"] for q in B}, "colbert": {q: C[q]["chunk"] for q in C},
        "rrf": {q: H[q]["chunk"] for q in H}, "score": ibrido_z("max"), "somma": ibrido_z("somma")}
rank_mm = ibrido_minmax()
righe = {n: valuta_domande(domande, rank[n], indice, k, soglia) for n in rank}
agg = {n: aggrega(righe[n]) for n in rank}
per_id = {n: {r["id"]: r for r in righe[n]} for n in rank}
agg_mm = aggrega(valuta_domande(domande, rank_mm, indice, k, soglia))

# controllo: BM25, ColBERT e RRF coincidono con la sezione 1 di ablation.txt (3 decimali)
sez1 = (base / "ablation.txt").read_text(encoding="utf-8").split("2. RIEPILOGO")[0]
for n, et in (("bm25", f"{CH} × bm25"), ("colbert", f"{CH} × colbert"), ("rrf", f"{CH} × ibrido")):
    riga = next(r for r in sez1.splitlines() if r.split("|")[0].strip() == et)
    attesi = [float(x) for x in re.findall(r"([\d.]+) ±", riga)]
    assert all(abs(agg[n]["totale"][m][0] - v) < 6e-4 for m, v in zip(METRICHE, attesi)), (n, attesi)

ids = [d["id"] for d in domande]
tipo = {d["id"]: d["tipo"] for d in domande}
ril = {d["id"]: rilevanza_domanda(d, indice, soglia)[1] for d in domande}


def provenienza(q: str, ch: int) -> str:
    """Da quale top-5 viene il chunk: entrambi, solo bm25, solo colbert o nessuno."""
    inb, inc = ch in B[q]["chunk"][:k], ch in C[q]["chunk"][:k]
    return "entrambi" if inb and inc else "bm25" if inb else "colbert" if inc else "nessuno"


def confronto(a: str, b: str, m: str, t: str | None = None) -> tuple:
    """Differenza media A − B sulla metrica m, IC 95% bootstrap e domande meglio / peggio / pari."""
    q = [i for i in ids if t is None or tipo[i] == t]
    d = np.array([per_id[a][i][m] - per_id[b][i][m] for i in q])
    boot = np.random.default_rng(0).choice(d, (N_BOOT, len(d))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())


# ---------------------------------------------------------------- testo
nomi = dict(COMB)
# troncati e tempi dall'ablation (i ranking portati da Colab non hanno info.json)
testo_abl = (base / "ablation.txt").read_text(encoding="utf-8")
info = {}
for n in ("bm25", "colbert"):
    et = f"{CH} × {n}"
    riga = next(r for r in testo_abl.split("2. RIEPILOGO")[0].splitlines() if r.split("|")[0].strip() == et)
    dettaglio = testo_abl.split(f"# {et}\n")[1].splitlines()[1]
    assert dettaglio.startswith("Chunk:"), dettaglio
    info[n] = {"celle": [c.strip() for c in riga.split("|")[-3:]], "dettaglio": dettaglio}
out = [
    "ABLATION STUDY — RETRIEVAL IBRIDO SUL CONTEXTUAL",
    "",
    f"Domande: {len(domande)} ({', '.join(f'{t} {sum(tipo[i] == t for i in ids)}' for t in TIPI)}). k = {k}.",
    f"Chunk rilevante: contiene almeno il {soglia:.0%} dei caratteri di un'evidenza, oppure almeno il {soglia:.0%} del chunk è evidenza.",
    "hit@5 = quota delle evidenze della domanda con almeno un chunk rilevante nei primi 5; failed@5 = 1 - hit@5.",
    "nDCG@5 e MRR@5 con rilevanza binaria dei chunk (rilevante per almeno un'evidenza della domanda).",
    "Valori: media ± deviazione standard di popolazione sulle domande.",
    "",
    "=" * 100, "1. RIEPILOGO PER COMBINAZIONE (tutte le domande)", "=" * 100, "",
]
intest = ["chunking × retriever"] + [NOMI[m] for m in METRICHE] + ["troncati", "indicizz. (s)", "ms/query"]
tab = []
for n, et in COMB:
    celle = info[n]["celle"] if n in info else ["—", "—", "—"]
    tab.append([et] + [_md(agg[n]["totale"][m]) for m in METRICHE] + celle)
out += [_tabella(intest, tab), ""]

out += ["=" * 100, "2. RIEPILOGO PER CATEGORIA (media ± deviazione standard)", "=" * 100, ""]
for m in METRICHE:
    out.append(f"--- {NOMI[m]} ---")
    intest = ["chunking × retriever"] + [f"{t} (n={sum(tipo[i] == t for i in ids)})" for t in TIPI]
    out += [_tabella(intest, [[et] + [_md(agg[n]["per_tipo"][t][m]) for t in TIPI] for n, et in COMB]), ""]

out += ["=" * 100, "3. CONFRONTI APPAIATI (stesse domande; differenza A − B, IC 95% bootstrap)", "=" * 100, "",
        f"* = l'intervallo non contiene lo 0. Bootstrap percentile, {N_BOOT} ricampionamenti delle domande, seme 0.",
        "meglio / peggio / pari = domande in cui A è sopra, sotto o uguale a B.", ""]
coppie = [("somma", "bm25"), ("somma", "colbert"), ("somma", "rrf"), ("somma", "score"),
          ("score", "bm25"), ("score", "colbert"), ("score", "rrf"), ("rrf", "bm25"), ("rrf", "colbert"), ("bm25", "colbert")]
for t in (None, *TIPI):
    n_t = len(ids) if t is None else sum(tipo[i] == t for i in ids)
    out.append(f"--- {'tutte le domande' if t is None else t} (n={n_t}) ---")
    tab = []
    for a, b in coppie:
        for m in ("hit", "ndcg", "mrr"):
            dm, lo, hi, p, mn, pa = confronto(a, b, m, t)
            sig = "*" if lo > 0 or hi < 0 else ""
            tab.append([f"{nomi[a].split(' × ')[1]} − {nomi[b].split(' × ')[1]}", NOMI[m], f"{dm:+.3f}{sig}",
                        f"[{lo:+.3f}; {hi:+.3f}]", str(p), str(mn), str(pa)])
    out += [_tabella(["A − B", "metrica", "differenza", "IC 95%", "meglio", "peggio", "pari"], tab, sinistra=2), ""]

out += ["=" * 100, "4. PROVENIENZA DEI CHUNK NELLE TOP-5 IBRIDE", "=" * 100, "",
        "Per ogni chunk nei primi 5 dell'ibrido: è nei primi 5 di entrambi i retriever, solo di BM25, solo di ColBERT o di nessuno.",
        "Tra parentesi quanti di quei chunk sono rilevanti.", ""]
for n in ("rrf", "score", "somma"):
    out.append(f"--- {nomi[n]} ---")
    tab = []
    for t in (None, *TIPI):
        q = [i for i in ids if t is None or tipo[i] == t]
        cont = {s: [0, 0] for s in ("entrambi", "bm25", "colbert", "nessuno")}
        for i in q:
            for ch in rank[n][i][:k]:
                s = provenienza(i, ch)
                cont[s][0] += 1
                cont[s][1] += ch in ril[i]
        tab.append([t or "tutte", str(len(q) * k)] + [f"{cont[s][0]} ({cont[s][1]})" for s in cont])
    out += [_tabella(["insieme", "chunk", "entrambi", "solo bm25", "solo colbert", "nessuno"], tab), ""]

out += ["=" * 100, "5. DETTAGLIO PER COMBINAZIONE", "=" * 100, ""]
for n, et in COMB:
    out += ["#" * 100, f"# {et}", "#" * 100]
    if n in info:
        out.append(info[n]["dettaglio"])
    elif n == "rrf":
        out.append(f"Ibrido: fusione RRF (k = {k_rrf}) dei ranking {CH} × bm25 e {CH} × colbert.")
    elif n == "score":
        out.append(f"Ibrido: fusione per punteggio (z-score per domanda, massimo dei due) dei ranking {CH} × bm25 e {CH} × colbert.")
    else:
        out.append(f"Ibrido: fusione per punteggio (z-score per domanda, somma dei due) dei ranking {CH} × bm25 e {CH} × colbert.")
    out.append("")
    tab = [[r["id"], r["tipo"], str(r["n_evidenze"]), str(r["n_rilevanti"])] + [f"{r[m]:.3f}" for m in METRICHE] for r in righe[n]]
    out += [_tabella(["id", "tipo", "evidenze", "chunk ril."] + [NOMI[m] for m in METRICHE], tab, sinistra=2), ""]
    a = agg[n]
    tab = [["totale", str(a["totale"]["n"])] + [f"{a['totale'][m][0]:.3f}" for m in METRICHE] + [f"{a['totale'][m][1]:.3f}" for m in METRICHE]]
    for t in TIPI:
        s = a["per_tipo"][t]
        tab.append([t, str(s["n"])] + [f"{s[m][0]:.3f}" for m in METRICHE] + [f"{s[m][1]:.3f}" for m in METRICHE])
    out += [_tabella(["insieme", "n"] + [f"{NOMI[m]} media" for m in METRICHE] + [f"{NOMI[m]} dev. std" for m in METRICHE], tab), ""]

mm = agg_mm["totale"]
out += [
    "=" * 100, "NOTE", "=" * 100,
    f"- {CH[0].upper() + CH[1:]}: chunk di {BASE_CH} ({FIN['dimensione']} token, overlap {FIN['overlap']}), ciascuno"
    " preceduto dal contesto generato con LLM (piano 04);"
    " la rilevanza usa gli offset del chunk.",
    f"- BM25, ColBERT e ibrido RRF sono gli stessi ranking di risultati/retrieval/ablation.txt ({CH}__bm25,"
    f" {CH}__colbert, {CH}__ibrido); le loro medie sono state ricontrollate contro la sezione 1 di ablation.txt.",
    f"- Ibrido RRF (piano 05): fusione RRF (Cormack et al. 2009, k = {k_rrf}): punteggio = somma di 1/(k + posizione)"
    " sulle liste in cui il chunk compare, sui primi 100 chunk di ciascuna lista.",
    "- Ibrido score (z): per ogni domanda i punteggi dei primi 100 chunk di ciascun retriever sono normalizzati con lo"
    " z-score ((punteggio − media) / deviazione standard di popolazione dei 100); un chunk presente in entrambe le liste"
    " prende il valore più alto dei due; i chunk si ordinano per valore decrescente, a parità l'id più basso."
    " La normalizzazione serve perché le scale sono diverse: il primo chunk vale in mediana 36,1 con BM25 e 19,7 con ColBERT.",
    "- Ibrido somma (z) (piano 05, task 6): stessi z-score, ma i valori delle due liste si sommano, con pesi uguali,"
    " così un chunk trovato da entrambi i retriever viene premiato. Un chunk assente dai primi 100 di una lista prende"
    " da quella lo z del 100° chunk, il più basso salvato: è un limite superiore del suo valore vero, che non si conosce."
    " Ordine decrescente, a parità l'id più basso.",
    "- Un chunk fuori dai primi 5 di entrambi i retriever non può entrare nei primi 5 dell'ibrido score (ha almeno"
    " 5 chunk sopra di sé nella propria lista); nell'RRF e nell'ibrido somma sì (colonna \"nessuno\" della sezione 4).",
    f"- Variante con normalizzazione min-max (il migliore vale 1, il 100° vale 0), non inclusa nelle tabelle: hit@5"
    f" {_md(mm['hit'])}, nDCG@5 {_md(mm['ndcg'])}, MRR@5 {_md(mm['mrr'])}. Con min-max il primo chunk di ciascun"
    " retriever vale sempre 1, quindi i due primi si contendono il primo posto solo per l'id.",
    "- Gli ibridi non hanno troncati né tempi propri: ereditano i troncati di ColBERT e costano la somma dei due"
    " retriever più una fusione trascurabile.",
    "- ColBERT: libreria ufficiale colbert-ai, punteggio esatto con colbert_score su tutti i chunk, senza indice PLAID."
    " Troncati: chunk oltre doc_maxlen 512 di ColBERT.",
    "",
]
testo = "\n".join(out)
(base / ("hybrid_ablation.txt" if CH == "contextual" else f"hybrid_ablation__{CH}.txt")).write_text(testo, encoding="utf-8")
print("\n".join(out[: out.index("2. RIEPILOGO PER CATEGORIA (media ± deviazione standard)") - 1]))
print("min-max:", {m: round(mm[m][0], 3) for m in METRICHE})

# ---------------------------------------------------------------- grafico
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COL = {"bm25": "#ec4647", "colbert": "#257de0", "entrambi": "#f2a600", "nessuno": "#00b894"}
GRIGIO = "#ececec"
SORG = list(COL)
cmap = ListedColormap([GRIGIO] + [COL[s] for s in SORG])  # 0 non rilevante, 1-4 rilevante per provenienza
ordine = [i for t in TIPI for i in sorted(x for x in ids if tipo[x] == t)]
PANNELLI = [("bm25", "BM25"), ("colbert", "ColBERT"), ("rrf", f"Ibrido RRF (k = {k_rrf})"), ("score", "Ibrido per score (z)")]
ETI_CAT = {"specifica": "specifiche", "sparsa": "sparse", "generale_lunga": "generali lunghe", "generale_breve": "generali brevi"}
n = len(ordine)
confini = np.cumsum([sum(tipo[i] == t for i in ordine) for t in TIPI])
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
fig, assi = plt.subplots(1, 4, figsize=(20, 19.5), dpi=150)
nessuno_ril = []
for j, (ax, (p, tit)) in enumerate(zip(assi, PANNELLI)):
    M = np.zeros((n, k), int)
    for r_i, q in enumerate(ordine):
        for c in range(k):
            ch = rank[p][q][c]
            if ch in ril[q]:
                s = p if p in ("bm25", "colbert") else provenienza(q, ch)
                M[r_i, c] = 1 + SORG.index(s)
                if s == "nessuno":
                    nessuno_ril.append((p, q, c + 1))
    R = M > 0
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-.5, k), minor=True)
    ax.set_yticks(np.arange(-.5, n), minor=True)
    ax.grid(which="minor", color="#ffffff", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(k), [f"{c}ª" for c in range(1, k + 1)])
    ax.xaxis.tick_top()
    ax.set_yticks(range(n), ordine, fontsize=7.5, color="#666666")
    for sp in ax.spines.values():
        sp.set_visible(False)
    for c in confini[:-1]:
        ax.axhline(c - .5, color="#191919", lw=1.6)
    inizio = 0
    for t, fine in zip(TIPI, confini if j == 0 else []):  # categoria in verticale, solo nel primo pannello
        ax.text(-1.55, (inizio + fine - 1) / 2, ETI_CAT[t], rotation=90, va="center", ha="center",
                fontsize=11, fontweight="bold", color="#191919")
        inizio = fine
    a = agg[p]["totale"]
    ax.set_title(f"{tit}\nhit {a['hit'][0]:.3f} · nDCG {a['ndcg'][0]:.3f} · MRR {a['mrr'][0]:.3f}",
                 fontsize=13, fontweight="bold", color="#191919", pad=30, loc="left")
    ax.set_xlabel("posizione nella top-5", color="#666666")
    ax.xaxis.set_label_position("top")
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
fig.suptitle(f"Chunk rilevanti nella top-5, domanda per domanda ({CH})", x=0.03, y=0.988, ha="left",
             fontsize=17, fontweight="bold", color="#191919")
leg = [Patch(color=COL["bm25"], label="BM25 / negli ibridi: solo dalla top-5 di BM25"),
       Patch(color=COL["colbert"], label="ColBERT / negli ibridi: solo dalla top-5 di ColBERT"),
       Patch(color=COL["entrambi"], label="negli ibridi: stesso chunk nella top-5 di entrambi")]
if nessuno_ril:
    leg.append(Patch(color=COL["nessuno"], label="negli ibridi: in nessuna delle due top-5"))
leg.append(Patch(color=GRIGIO, label="non rilevante"))
fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.03, 0.972), ncol=len(leg), frameon=False, fontsize=10.5)
fig.subplots_adjust(left=0.06, right=0.99, top=0.905, bottom=0.02, wspace=0.32)
fig.savefig(RADICE / f"risultati/retrieval/grafici/rilevanti_top5_{CH}.png", facecolor="white")
print("grafico scritto; rilevanti da nessuna top-5:", nessuno_ril)
