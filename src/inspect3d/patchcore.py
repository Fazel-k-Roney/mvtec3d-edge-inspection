"""PatchCore: memory bank of good patch features, greedy coreset and nearest-neighbour scoring."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def aggregate(feats: np.ndarray, k: int = 3) -> np.ndarray:
    """Average each patch with its k x k neighbours: (g, g, d) -> (g, g, d)."""
    x = torch.from_numpy(feats).permute(2, 0, 1).unsqueeze(0)
    x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
    return x[0].permute(1, 2, 0).numpy()


def greedy_coreset(bank: np.ndarray, ratio: float, proj_dim: int = 128, seed: int = 0) -> np.ndarray:
    """Pick indices that cover the bank well (farthest-point sampling on a random projection)."""
    n = len(bank)
    m = max(1, int(n * ratio))
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(bank)
    if x.shape[1] > proj_dim:
        proj = rng.standard_normal((x.shape[1], proj_dim)).astype(np.float32)
        x = x @ torch.from_numpy(proj)
    selected = [int(rng.integers(n))]
    min_dist = torch.cdist(x, x[selected]).squeeze(1)
    for _ in range(m - 1):
        idx = int(torch.argmax(min_dist))
        selected.append(idx)
        min_dist = torch.minimum(min_dist, torch.cdist(x, x[idx : idx + 1]).squeeze(1))
    return np.array(selected)


class PatchCore:
    """Memory bank of good patches; a test patch's score is its distance to the nearest one."""

    def __init__(self, coreset_ratio: float = 0.1) -> None:
        self.coreset_ratio = coreset_ratio
        self.bank: np.ndarray | None = None

    def fit(self, feature_maps: list[np.ndarray]) -> None:
        """Build the bank from (g, g, d) feature maps of good images."""
        dim = feature_maps[0].shape[-1]
        bank = np.concatenate([aggregate(f).reshape(-1, dim) for f in feature_maps])
        self.bank = bank[greedy_coreset(bank, self.coreset_ratio)].astype(np.float32)

    def score(self, feats: np.ndarray) -> np.ndarray:
        """Return a (g, g) map of nearest-neighbour distances for one feature map."""
        if self.bank is None:
            raise RuntimeError("call fit() or load() first")
        g, _, dim = feats.shape
        q = torch.from_numpy(aggregate(feats).reshape(-1, dim))
        d = torch.cdist(q, torch.from_numpy(self.bank)).min(dim=1).values
        return d.reshape(g, g).numpy()

    def save(self, path: str | Path) -> None:
        """Save the memory bank as .npy."""
        np.save(path, self.bank)

    def load(self, path: str | Path) -> None:
        """Load a memory bank saved with save()."""
        self.bank = np.load(path)
