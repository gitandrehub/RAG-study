"""Divisione del corpus in parti da far leggere ai sotto-agenti, e quote di domande."""


def dividi_in_parti(token_per_doc: list[tuple[str, int]], max_token: int) -> list[list[str]]:
    """Documenti consecutivi (stesso corso vicino) senza superare `max_token`.
    Un documento non si spezza mai: se da solo supera il massimo, sta da solo."""
    parti: list[list[str]] = []
    corrente: list[str] = []
    somma = 0
    for doc, n in token_per_doc:
        if corrente and somma + n > max_token:
            parti.append(corrente)
            corrente, somma = [], 0
        corrente.append(doc)
        somma += n
    if corrente:
        parti.append(corrente)
    return parti


def quote_domande(token_parti: list[int], totale: int) -> list[int]:
    """Una domanda garantita per parte, il resto in proporzione ai token
    (metodo dei resti più grandi), così la somma è esattamente `totale`."""
    n = len(token_parti)
    if totale < n:
        raise ValueError("servono almeno tante domande quante parti")
    restanti = totale - n
    somma = sum(token_parti)
    esatte = [restanti * t / somma for t in token_parti]
    quote = [1 + int(e) for e in esatte]
    ordine = sorted(range(n), key=lambda i: (-(esatte[i] - int(esatte[i])), i))
    for i in ordine[: totale - sum(quote)]:
        quote[i] += 1
    return quote
