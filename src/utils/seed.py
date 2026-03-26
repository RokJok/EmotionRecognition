from __future__ import annotations

import platform
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_env_info() -> dict:
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import torchaudio

        info["torchaudio_version"] = torchaudio.__version__
    except Exception:
        info["torchaudio_version"] = "unavailable"
    try:
        import librosa

        info["librosa_version"] = librosa.__version__
    except Exception:
        info["librosa_version"] = "unavailable"
    return info
