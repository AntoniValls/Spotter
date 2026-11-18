"""
Thin wrapper around hloc's NetVLAD extractor for use in spotter / gsv_exploit.

The underlying model (VGG16-NetVLAD-Pitts30K) is loaded from hloc and its
pretrained weights are auto-downloaded from ETHZ on first use:
  https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat

Output: 4096-D unit-norm float32 descriptor (VGG16 + NetVLAD + whitening).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF

_REPO_ROOT = Path(__file__).resolve().parents[2]   # repo root (file is at features/descriptors/)
_HLOC_PATH = _REPO_ROOT / "modules" / "Hierarchical-Localization"
if str(_HLOC_PATH) not in sys.path:
    sys.path.insert(0, str(_HLOC_PATH))

from hloc.extractors.netvlad import NetVLAD as _HlocNetVLAD  # noqa: E402


class NetVLADExtractor:
    """Wraps hloc's NetVLAD for single-image and batch inference.

    Parameters
    ----------
    model_name : str
        One of the keys in hloc NetVLAD.checkpoint_urls.
        Default "VGG16-NetVLAD-Pitts30K".
    whiten : bool
        Apply the learned whitening layer (4096-D output).  Default True.
    device : torch.device | None
        Inferred from CUDA availability if None.
    """

    OUTPUT_DIM = 4096  # with whiten=True

    def __init__(
        self,
        model_name: str = "VGG16-NetVLAD-Pitts30K",
        whiten: bool = True,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[NetVLAD] Loading {model_name} (whiten={whiten}) …")
        self._model = (
            _HlocNetVLAD({"model_name": model_name, "whiten": whiten})
            .eval()
            .to(self.device)
        )

    # ── inference ─────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def describe(self, image_path: str | Path) -> np.ndarray:
        """Load an image and return a [4096] float32 unit-norm descriptor."""
        from PIL import Image as _PIL
        img = _PIL.open(image_path).convert("RGB")
        t = TF.to_tensor(img).unsqueeze(0).to(self.device)   # [1, 3, H, W] in [0, 1]
        out = self._model({"image": t})
        return out["global_descriptor"].squeeze(0).cpu().numpy()

    @torch.inference_mode()
    def describe_tensor(self, image_tensor: torch.Tensor) -> np.ndarray:
        """Accept a pre-loaded [1,3,H,W] or [3,H,W] tensor and return [4096] descriptor."""
        t = image_tensor if image_tensor.dim() == 4 else image_tensor.unsqueeze(0)
        t = t.to(self.device)
        out = self._model({"image": t})
        return out["global_descriptor"].squeeze(0).cpu().numpy()

    @torch.inference_mode()
    def describe_batch(
        self,
        image_paths: list[str | Path],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Return [N, 4096] float32 descriptors for a list of image paths."""
        from PIL import Image as _PIL
        descs: list[np.ndarray] = []
        for i in range(0, len(image_paths), batch_size):
            imgs = [
                TF.to_tensor(_PIL.open(p).convert("RGB"))
                for p in image_paths[i : i + batch_size]
            ]
            x = torch.stack(imgs).to(self.device)
            out = self._model({"image": x})
            descs.append(out["global_descriptor"].cpu().numpy())
        return np.concatenate(descs, axis=0)
