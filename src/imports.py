"""Lecture atomique des six paramètres du projet."""
import json
from src.chaos import ChaosKey, validate_key


def lire_cle(data: bytes) -> ChaosKey:
    if len(data) > 4096:
        raise ValueError("Le fichier de paramètres dépasse 4 Kio.")
    params = json.loads(data.decode("utf-8-sig"))
    if not isinstance(params, dict) or set(params) != set(ChaosKey().to_dict()):
        raise ValueError("Les six champs x0, r, v0, q_tent, w0 et p sont requis.")
    if any(type(v) not in (float, int) for v in params.values()):
        raise ValueError("Chaque paramètre doit être un nombre JSON.")
    key = ChaosKey(**{k: float(v) for k, v in params.items()})
    validate_key(key)
    return key
