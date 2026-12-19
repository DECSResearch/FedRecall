import numpy as np
import torch
from typing import List, Dict, Optional

def fedavg(weights_list: List[Dict[str, np.ndarray]], 
           sample_sizes: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
    """
    Equal-client mean of model weights, including BatchNorm statistics.
    Args:
        weights_list: List of state dictionaries from clients (numpy arrays).
        sample_sizes: Optional counts for length validation only.
    Returns:
        Dictionary of averaged weights.
    """
    if not weights_list:
        raise ValueError("Empty weights list")
    
    n_clients = len(weights_list)

    if sample_sizes is not None and len(sample_sizes) != n_clients:
        raise ValueError("Mismatched number of weights and sample sizes")

    # Convert one tensor at a time, without duplicating an entire round of models.
    global_weights = {}
    for key, template in weights_list[0].items():
        global_weights[key] = np.zeros_like(template, dtype=np.float32)
        for client_weights in weights_list:
            global_weights[key] += client_weights[key].astype(np.float32, copy=False) / n_clients
        # For BN counters, keep integral semantics by rounding
        if "num_batches_tracked" in key:
            global_weights[key] = np.round(global_weights[key]).astype(np.int64).astype(np.float32)

    return global_weights


def get_model_weights(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """
    Extract model parameters and buffers as numpy arrays.
    """
    weights = {}
    # Include model parameters
    for name, param in model.named_parameters():
        weights[name] = param.detach().cpu().numpy()
    # Include buffers (e.g., BatchNorm running stats)
    for name, buf in model.named_buffers():
        weights[name] = buf.detach().cpu().numpy()
    return weights


def set_model_weights(model, weights, device=None):
    for name, param in model.named_parameters():
        if name in weights:
            weight_tensor = torch.from_numpy(
                weights[name] if isinstance(weights[name], np.ndarray)
                else np.array(weights[name], dtype=np.float32)
            )
            if device is not None:
                weight_tensor = weight_tensor.to(device)
            param.data.copy_(weight_tensor)

    for name, buf in model.named_buffers():
        if name in weights:
            weight_value = weights[name]
            # Accept numpy arrays and numpy/python scalars
            if isinstance(weight_value, np.ndarray):
                weight_tensor = torch.from_numpy(weight_value)
            else:
                # numpy scalar (e.g., np.float32, np.int64) or python scalar
                if np.isscalar(weight_value):
                    weight_tensor = torch.tensor(weight_value)
                else:
                    raise TypeError(f"Unsupported type for buffer {name}: {type(weight_value)}")

            # Ensure dtype/device match target buffer
            if device is not None:
                weight_tensor = weight_tensor.to(device)
            weight_tensor = weight_tensor.to(dtype=buf.dtype)
            buf.data.copy_(weight_tensor)
    return model
