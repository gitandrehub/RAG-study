"""Tokenizer di riferimento: restituisce gli span di carattere di ogni token.

Lavorare sugli offset (e non sugli id) permette di tagliare il testo originale
senza ricostruirlo dai token, e di riusare gli stessi confini nel late chunking.
"""

from typing import Protocol


class Tokenizzatore(Protocol):
    def offsets(self, testo: str) -> list[tuple[int, int]]:
        """Span (inizio, fine) di ogni token, senza token speciali."""
        ...


class TokenizzatoreHF:
    def __init__(self, nome: str) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(nome)
        # Tokenizziamo documenti interi: il limite di lunghezza del modello non
        # c'entra qui, quindi evitiamo il warning a ogni documento lungo.
        self._tok.model_max_length = 10**9

    def offsets(self, testo: str) -> list[tuple[int, int]]:
        enc = self._tok(testo, add_special_tokens=False, return_offsets_mapping=True)
        return [(a, b) for a, b in enc["offset_mapping"] if b > a]


def token_nello_span(offsets: list[tuple[int, int]], inizio: int, fine: int) -> int:
    """Token del documento interamente dentro [inizio, fine). Si contano sugli
    offset del documento intero: ritokenizzare il chunk da solo darebbe numeri
    diversi quando il confine cade a metà parola."""
    from bisect import bisect_left, bisect_right

    starts = [a for a, _ in offsets]
    primo = bisect_left(starts, inizio)
    ultimo = bisect_right(starts, fine) - 1
    while ultimo >= primo and offsets[ultimo][1] > fine:
        ultimo -= 1
    return max(ultimo - primo + 1, 0)
