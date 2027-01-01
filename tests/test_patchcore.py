"""Tests for PatchCore on small synthetic feature maps (no dataset needed)."""

import numpy as np

from inspect3d.patchcore import PatchCore, greedy_coreset


def test_coreset_size_and_unique() -> None:
    bank = np.random.default_rng(0).standard_normal((500, 16)).astype(np.float32)
    idx = greedy_coreset(bank, ratio=0.1)
    assert len(idx) == 50
    assert len(set(idx.tolist())) == 50


def test_anomaly_gets_highest_score() -> None:
    """The peak lies in the 3x3 neighbourhood of the anomaly (aggregation spreads it)."""
    rng = np.random.default_rng(0)
    good = [rng.normal(0, 0.01, (8, 8, 16)).astype(np.float32) for _ in range(5)]
    model = PatchCore(coreset_ratio=0.5)
    model.fit(good)
    test = rng.normal(0, 0.01, (8, 8, 16)).astype(np.float32)
    test[4, 4] += 5.0
    scores = model.score(test)
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    assert abs(row - 4) <= 1 and abs(col - 4) <= 1
    assert scores.max() > 10 * scores[0, 0]
