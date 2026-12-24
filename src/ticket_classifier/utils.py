import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():          # Colab GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Mac GPU
        return torch.device("mps")
    return torch.device("cpu")
