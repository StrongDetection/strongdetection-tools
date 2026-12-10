import numpy as np
import pytest

from strongdetection_tools import teglie
from strongdetection_tools.teglie.augmentation import _shift_axis


@pytest.fixture
def batch():
    return np.random.default_rng(1).normal(size=(3, 11, 11, 4)).astype(np.float32)


def test_transforms_are_distinct_and_keep_bands(batch):
    copies = [teglie.apply_transform(batch, n) for n in teglie.TRANSFORMS]
    assert len({c.tobytes() for c in copies}) == 8
    for c in copies:
        # same pixels per image and band: nothing lost, bands not mixed
        np.testing.assert_array_equal(np.sort(c.reshape(3, -1, 4), axis=1),
                                      np.sort(batch.reshape(3, -1, 4), axis=1))


def test_transpose_and_antitranspose(batch):
    img = batch[0]
    np.testing.assert_array_equal(teglie.apply_transform(img, "transpose"), img.transpose(1, 0, 2))
    np.testing.assert_array_equal(teglie.apply_transform(img, "antitranspose"),
                                  np.rot90(img.transpose(1, 0, 2), 2))


@pytest.mark.parametrize("variant,k", [("none", 1), ("R", 4), ("RF", 6), ("RFT", 8)])
def test_expand_variants(batch, variant, k):
    images, source, names = teglie.expand_variants(batch, variant)
    assert len(images) == len(source) == len(names) == 3 * k
    for img, s, name in zip(images, source, names):
        np.testing.assert_array_equal(img, teglie.apply_transform(batch[s], name))


def test_expand_commutes_with_normalisation(batch):
    raw = batch * 1e-9
    np.testing.assert_array_equal(teglie.normalize(teglie.expand_variants(raw)[0]),
                                  teglie.expand_variants(teglie.normalize(raw))[0])


def test_channels_first_is_rejected():
    with pytest.raises(ValueError, match="channels-last"):
        teglie.expand_variants(np.zeros((2, 4, 101, 101)))


def test_shift_axis():
    row = np.arange(5.0)[:, None, None]
    np.testing.assert_allclose(_shift_axis(row, 1, 0).ravel(), [1, 2, 3, 4, 4])
    np.testing.assert_allclose(_shift_axis(row, -1, 0).ravel(), [0, 0, 1, 2, 3])
    np.testing.assert_allclose(_shift_axis(row, 0.5, 0).ravel(), [0.5, 1.5, 2.5, 3.5, 4])


def _peak_offsets(mode):
    """Displacement of a single bright pixel, one pair per image."""
    x = np.zeros((200, 101, 101, 1), dtype=np.float32)
    x[:, 50, 50] = 1
    out = teglie.random_shift_flip(x, np.random.default_rng(2), shift_mode=mode, flip=False)[..., 0]
    grid = np.arange(101) - 50
    return np.stack([(out.sum(axis=2) * grid).sum(axis=1),
                     (out.sum(axis=1) * grid).sum(axis=1)], axis=1)


def test_teglie_shift_is_always_the_full_five_percent():
    np.testing.assert_allclose(np.abs(_peak_offsets("teglie")), 5.05, atol=1e-3)


def test_uniform_shift_spans_the_range():
    offsets = np.abs(_peak_offsets("uniform"))
    assert offsets.max() <= 5.051
    assert offsets.min() < 1 and offsets.max() > 4


def test_flips_only(batch):
    out = teglie.random_shift_flip(batch, np.random.default_rng(3), shift=0)
    for img, orig in zip(out, batch):
        options = [orig, orig[::-1], orig[:, ::-1], orig[::-1, ::-1]]
        assert any(np.array_equal(img, o) for o in options)


def test_random_is_reproducible_and_leaves_the_input_alone(batch):
    before = batch.copy()
    a = teglie.random_shift_flip(batch, np.random.default_rng(4))
    b = teglie.random_shift_flip(batch, np.random.default_rng(4))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(batch, before)
    assert a.dtype == np.float32
    assert teglie.random_shift_flip(batch[0], np.random.default_rng(4)).shape == batch[0].shape


def test_noise_is_independent_between_bands_and_images():
    x = np.zeros((2, 101, 101, 4), dtype=np.float32)
    noise = teglie.add_gaussian_noise(x, 1e-11, np.random.default_rng(5))
    np.testing.assert_allclose(noise.std(), 1e-11, rtol=0.05)
    assert not np.array_equal(noise[0], noise[1])
    assert not np.array_equal(noise[..., 0], noise[..., 1])
