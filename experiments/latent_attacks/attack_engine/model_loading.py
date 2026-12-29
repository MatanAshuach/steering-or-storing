"""Frozen latent models, on CPU or GPU."""
from common.latent_models import LatentModel
from attack_engine.engine import MODELS, freeze, load


def load_model(name="gpt2_coconut", device="cuda"):
    """The GPT-2 Coconut branch of the shared loader ignores its device argument, so the device is passed here."""
    if name != "gpt2_coconut":
        return freeze(load(MODELS[name], device=device))
    from common.model_utils import load_coconut, GSM_CKPT
    wrapped, tok, ids = load_coconut(GSM_CKPT, device=device)
    return freeze(LatentModel(name, wrapped.base_causallm, tok, wrapped.embedding, {ids["eos"]},
                              dict(start_id=ids["start"], end_id=ids["end"], latent_id=ids["latent"], coconut=wrapped)))
