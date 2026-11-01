"""Check that no image is shared between train, val and test."""
import itertools

import numpy as np
import pytest

import config
import prepare

PAIRS = list(itertools.combinations(prepare.GROUPS, 2))
NEAR_COPY_RMS = 0.01  # pixel difference on the 0..1 scale


@pytest.fixture(scope="module")
def data():
    if not config.NPZ_PATH.exists():
        pytest.skip("No data/faces_64.npz yet. Run python prepare.py first.")
    with np.load(config.NPZ_PATH) as d:
        return {key: d[key] for key in d.files}


def test_shapes_and_values(data):
    n = len(data["labels"])
    assert data["images"].shape == (n, config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)
    assert data["images"].min() >= 0.0 and data["images"].max() <= 1.0
    assert set(data["labels"].tolist()) <= set(range(len(data["people"])))
    assert len(data["groups"]) == len(data["positions"]) == len(data["sources"]) == n


def test_each_file_used_once(data):
    sources, counts = np.unique(data["sources"], return_counts=True)
    assert (counts == 1).all(), f"Used more than once: {sources[counts > 1][:5]}"


def test_gap_between_groups(data):
    """Neighbouring images of one person are never in two groups."""
    for label in np.unique(data["labels"]):
        mine = data["labels"] == label
        order = np.argsort(data["positions"][mine])
        pos, groups = data["positions"][mine][order], data["groups"][mine][order]
        change = groups[1:] != groups[:-1]
        assert (np.diff(pos)[change] > config.GAP).all(), f"No gap for {data['people'][label]}"


@pytest.mark.parametrize("a, b", PAIRS)
def test_no_copy_in_two_groups(data, a, b):
    in_a, in_b = data["groups"] == a, data["groups"] == b
    if not in_a.any() or not in_b.any():
        pytest.skip(f"No {a} or no {b} images.")
    xa = data["images"][in_a].reshape(in_a.sum(), -1).astype(np.float64)
    xb = data["images"][in_b].reshape(in_b.sum(), -1).astype(np.float64)
    # all pairwise distances: (x - y)^2 = x^2 + y^2 - 2xy
    d2 = (xa ** 2).sum(1)[:, None] + (xb ** 2).sum(1)[None, :] - 2 * xa @ xb.T
    rms = np.sqrt(np.maximum(d2, 0) / xa.shape[1])
    i, j = np.unravel_index(rms.argmin(), rms.shape)
    assert rms[i, j] > NEAR_COPY_RMS, (
        f"{data['sources'][in_a][i]} ({a}) and {data['sources'][in_b][j]} ({b}) "
        f"are copies (difference {rms[i, j]:.4f})")


def test_every_person_in_every_group(data):
    for group in prepare.GROUPS:
        present = set(data["labels"][data["groups"] == group].tolist())
        missing = [str(p) for i, p in enumerate(data["people"]) if i not in present]
        assert not missing, f"No {group} images for {missing}"

