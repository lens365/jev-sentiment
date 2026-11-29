"""Strip optimizer state from an XLM-R training checkpoint."""
import sys

import torch
from safetensors.torch import save_file

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
state = checkpoint["model"]
assert state and all(isinstance(v, torch.Tensor) for v in state.values())
save_file({k: v.contiguous() for k, v in state.items()}, sys.argv[2])
print({"step": checkpoint["step"], "epoch_done": checkpoint["epoch_done"], "tensors": len(state)})
