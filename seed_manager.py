import os, random, hashlib
import numpy as np
import torch

def set_global_seed(seed: int):
    """Set all relevant RNG seeds and environment flags for reproducibility.
    Safe to call multiple times (idempotent per seed).
    """
    if seed is None:
        return
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hash_file(path: str):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def emit_meta(meta_path: str, data: dict):
    import json, time
    data = dict(data)
    data['timestamp'] = data.get('timestamp') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, 'w') as f:
        json.dump(data, f, indent=2, sort_keys=True)
