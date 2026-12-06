"""Pruebas de la reconstrucción mínima del módulo base (no del original)."""

import numpy as np
import pytest

from cmva_extractor_late_fusion import CMVABlocks, CMVALateFusionExtractor


def two_block_blocks(T=200, seed=0):
    rng = np.random.default_rng(seed)
    times = np.arange(T) * 512 / 22050
    return CMVABlocks(
        times=times,
        blocks={"a": rng.standard_normal((T, 3)), "b": rng.standard_normal((T, 2))},
    )


def test_fused_ssm_is_symmetric_with_unit_diagonal_and_weights_sum_to_one():
    ext = CMVALateFusionExtractor()
    lf = ext.late_fusion_ssm(two_block_blocks(), weights={"a": 0.6, "b": 0.4})
    S = lf.fused_ssm
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1.0)
    assert sum(lf.weights.values()) == pytest.approx(1.0)


def test_novelty_peaks_near_regime_change():
    rng = np.random.default_rng(4)
    x = np.vstack([rng.normal(0, 1, (150, 4)), rng.normal(5, 1, (150, 4))])
    blocks = CMVABlocks(times=np.arange(300) * 512 / 22050, blocks={"a": x})
    ext = CMVALateFusionExtractor()
    lf = ext.late_fusion_ssm(blocks, weights={"a": 1.0})
    nov, _ = ext.novelty_curve_from_ssm(lf.fused_ssm, kernel_size=64)
    assert abs(int(np.argmax(nov)) - 150) <= 8


def test_extraction_from_wav_gives_aligned_blocks_with_paper_dimensions(tmp_path):
    from scipy.io import wavfile

    sr, hop = 22050, 512
    t = np.arange(sr * 4) / sr
    y = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    y[:: sr // 2] += 1.0  # clics cada medio segundo
    path = tmp_path / "clicks.wav"
    wavfile.write(path, sr, y.astype(np.float32))

    blocks = CMVALateFusionExtractor(sr=sr, hop_length=hop).extract_blocks_from_file(path)
    T = blocks.times.shape[0]
    assert blocks.blocks["energy"].shape == (T, 7)
    assert blocks.blocks["timbre"].shape == (T, 13)
    assert blocks.blocks["harmony"].shape == (T, 12)
    assert blocks.blocks["rhythm"].shape == (T, 8)
    assert blocks.blocks["mel"].shape == (T, 128)
    assert blocks.times[1] - blocks.times[0] == pytest.approx(hop / sr)
    assert all(np.all(np.isfinite(v)) for v in blocks.blocks.values())


def test_unsupported_fusion_raises():
    ext = CMVALateFusionExtractor()
    with pytest.raises(NotImplementedError):
        ext.late_fusion_ssm(two_block_blocks(), fusion_method="snf", weights={"a": 1.0})
