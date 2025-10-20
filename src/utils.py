import time
import os
import psutil
import json
import numpy as np
from contextlib import contextmanager

def set_global_seed(seed: int = 42):
    try:
        import random
        random.seed(seed)
        np.random.seed(seed)
    except Exception:
        pass

@contextmanager
def time_memory_logger():
    proc = psutil.Process(os.getpid())
    start_time = time.perf_counter()
    start_mem = proc.memory_info().rss
    peak_mem = start_mem
    try:
        yield lambda: None
    finally:
        end_time = time.perf_counter()
        # psutil does not track peak RSS natively, approximate with current
        end_mem = proc.memory_info().rss
        peak_mem = max(start_mem, end_mem)
        print(f"[time] {end_time - start_time:.3f}s  [rss] {end_mem/1e9:.3f} GB")

def summarize_runtime(out_path: str, model_name: str, fit_s: float, pred_s: float, peak_gb: float, meta: dict):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    row = dict(model=model_name, fit_seconds=fit_s, predict_seconds=pred_s, peak_gb=peak_gb)
    row.update(meta or {})
    if os.path.exists(out_path):
        import pandas as pd
        df = pd.read_csv(out_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(out_path, index=False)
    else:
        import pandas as pd
        pd.DataFrame([row]).to_csv(out_path, index=False)

def ensure_float32(X):
    import pandas as pd
    if isinstance(X, pd.DataFrame):
        for c in X.columns:
            if pd.api.types.is_float_dtype(X[c]):
                X[c] = X[c].astype(np.float32)
        return X
    return X.astype(np.float32)

def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def train_val_split_idx(n, val_frac=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    val_n = int(val_frac * n)
    val_idx = idx[:val_n]
    train_idx = idx[val_n:]
    return train_idx, val_idx
