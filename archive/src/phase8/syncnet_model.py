"""
Task 5 V2: SyncNet Architecture matching official joonson/syncnet_python.
Imports official architecture directly from official_syncnet_model.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from src.phase8.official_syncnet_model import S

class SyncNetWrapper(nn.Module):
    def __init__(self, num_layers_in_fc_layers=1024):
        super(SyncNetWrapper, self).__init__()
        self.net = S(num_layers_in_fc_layers=num_layers_in_fc_layers)

    def forward_lip(self, x):
        out = self.net.forward_lip(x)
        return F.normalize(out, p=2, dim=1)

    def forward_aud(self, x):
        out = self.net.forward_aud(x)
        return F.normalize(out, p=2, dim=1)

def load_syncnet_model(model_path: Path, device: torch.device = torch.device("cpu")) -> SyncNetWrapper:
    wrapper = SyncNetWrapper(num_layers_in_fc_layers=1024)
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    cleaned_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned_dict[k[7:]] = v
        else:
            cleaned_dict[k] = v
    wrapper.net.load_state_dict(cleaned_dict)
    wrapper.to(device)
    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad = False
    return wrapper
