"""Scelta del dispositivo di calcolo per DPR e ColBERT."""

DISPOSITIVI = ("auto", "cpu", "cuda", "dml")


def scegli(nome: str):
    """torch.device per `nome`: "auto" = CUDA se c'è, altrimenti CPU;
    "dml" = GPU via DirectML (pacchetto torch-directml, solo DPR)."""
    import torch

    if nome not in DISPOSITIVI:
        raise ValueError(f"dispositivo sconosciuto: {nome} (ammessi: {', '.join(DISPOSITIVI)})")
    if nome == "dml":
        import torch_directml

        return torch_directml.device()
    if nome == "auto":
        nome = "cuda" if torch.cuda.is_available() else "cpu"
    if nome == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("dispositivo cuda richiesto ma CUDA non è disponibile")
    return torch.device(nome)


def descrizione(dev) -> str:
    """Nome leggibile del dispositivo, per info.json."""
    import torch

    if getattr(dev, "type", "") == "cuda":
        return f"cuda ({torch.cuda.get_device_name(dev)})"
    if getattr(dev, "type", "") == "cpu":
        return f"cpu ({torch.get_num_threads()} thread)"
    return str(dev)
