"""Model loading and device helpers for the command-line workflows."""

import argparse

import torch

from .model import MultiModalBioCLIP

ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
CHEMBERTA_MODEL = "DeepChem/ChemBERTa-100M-MLM"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def resolve_device(name):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose auto, cpu, cuda, or cuda:N")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def load_backbone(model_name, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    return tokenizer, model


def load_checkpoint(path, device):
    model = MultiModalBioCLIP()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.to(device).eval()
