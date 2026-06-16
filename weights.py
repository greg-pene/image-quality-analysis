"""Download and convert idealo NIMA Keras weights to PyTorch state dicts."""
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import torch

WEIGHTS_DIR = Path(__file__).parent / "weights"

HDF5_URLS = {
    "aesthetic": "https://raw.githubusercontent.com/idealo/image-quality-assessment/master/models/MobileNet/weights_mobilenet_aesthetic_0.07.hdf5",
    "technical": "https://raw.githubusercontent.com/idealo/image-quality-assessment/master/models/MobileNet/weights_mobilenet_technical_0.11.hdf5",
}
HDF5_FILES = {
    "aesthetic": "weights_mobilenet_aesthetic_0.07.hdf5",
    "technical": "weights_mobilenet_technical_0.11.hdf5",
}
PT_FILES = {
    "aesthetic": "nima_aesthetic.pt",
    "technical": "nima_technical.pt",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {dest.name} ...", flush=True)

    def progress(count, block, total):
        if total > 0:
            print(f"\r  {min(100, count*block*100//total)}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=progress)
    print()


def _get_hdf5(model_type: str) -> Path:
    path = WEIGHTS_DIR / HDF5_FILES[model_type]
    if not path.exists():
        _download(HDF5_URLS[model_type], path)
    return path


def _bn_weights(f, prefix: str) -> tuple:
    """Return (gamma, beta, mean, var) for a BN layer from hdf5."""
    g = f[f"{prefix}_bn"][f"{prefix}_bn"]
    return (
        torch.from_numpy(g["gamma:0"][:]),
        torch.from_numpy(g["beta:0"][:]),
        torch.from_numpy(g["moving_mean:0"][:]),
        torch.from_numpy(g["moving_variance:0"][:]),
    )


def _conv_weight(f, key: str, subkey: str = "kernel:0") -> torch.Tensor:
    """Load Keras conv weight (H,W,C_in,C_out) → PyTorch (C_out,C_in,H,W)."""
    w = f[key][key][subkey][:]
    if w.ndim == 4:
        return torch.from_numpy(w.transpose(3, 2, 0, 1))
    return torch.from_numpy(w)


def _dw_weight(f, key: str) -> torch.Tensor:
    """Keras depthwise (H,W,C,1) → PyTorch (C,1,H,W)."""
    w = f[key][key]["depthwise_kernel:0"][:]
    return torch.from_numpy(w.transpose(2, 3, 0, 1))


def convert_keras_to_pytorch(model_type: str) -> dict:
    """Return a PyTorch state_dict from the Keras hdf5 weights."""
    hdf5 = _get_hdf5(model_type)
    sd = {}

    with h5py.File(hdf5, "r") as f:
        # --- stem: conv1 + conv1_bn ---
        sd["backbone.stem_conv.weight"] = _conv_weight(f, "conv1")
        gamma, beta, mean, var = _bn_weights(f, "conv1")
        sd["backbone.stem_bn.weight"] = gamma
        sd["backbone.stem_bn.bias"] = beta
        sd["backbone.stem_bn.running_mean"] = mean
        sd["backbone.stem_bn.running_var"] = var
        sd["backbone.stem_bn.num_batches_tracked"] = torch.tensor(0)

        # --- depthwise-separable layers 1..13 ---
        for i in range(1, 14):
            base = f"backbone.layers.{i-1}"
            dw_key = f"conv_dw_{i}"
            pw_key = f"conv_pw_{i}"

            # Depthwise conv
            sd[f"{base}.dw_conv.weight"] = _dw_weight(f, dw_key)
            gamma, beta, mean, var = _bn_weights(f, dw_key)
            sd[f"{base}.dw_bn.weight"] = gamma
            sd[f"{base}.dw_bn.bias"] = beta
            sd[f"{base}.dw_bn.running_mean"] = mean
            sd[f"{base}.dw_bn.running_var"] = var
            sd[f"{base}.dw_bn.num_batches_tracked"] = torch.tensor(0)

            # Pointwise conv
            sd[f"{base}.pw_conv.weight"] = _conv_weight(f, pw_key)
            gamma, beta, mean, var = _bn_weights(f, pw_key)
            sd[f"{base}.pw_bn.weight"] = gamma
            sd[f"{base}.pw_bn.bias"] = beta
            sd[f"{base}.pw_bn.running_mean"] = mean
            sd[f"{base}.pw_bn.running_var"] = var
            sd[f"{base}.pw_bn.num_batches_tracked"] = torch.tensor(0)

        # --- classification head ---
        dense = f["dense_1"]["dense_1"]
        # Keras Linear: (in, out) → PyTorch: (out, in)
        sd["head.1.weight"] = torch.from_numpy(dense["kernel:0"][:].T)
        sd["head.1.bias"] = torch.from_numpy(dense["bias:0"][:])

    return sd


def get_state_dict(model_type: str) -> dict:
    """Return cached PyTorch state dict (convert from hdf5 if needed)."""
    pt_path = WEIGHTS_DIR / PT_FILES[model_type]
    if not pt_path.exists():
        print(f"Converting {model_type} Keras weights to PyTorch ...")
        sd = convert_keras_to_pytorch(model_type)
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(sd, pt_path)
        print("Done.")
    return torch.load(pt_path, map_location="cpu", weights_only=True)
