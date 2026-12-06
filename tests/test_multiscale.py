"""Pruebas de la fase multiescala: ventanas, dependencia no lineal y guardas numéricas."""

from pathlib import Path

import numpy as np
import pytest

import cmva_extractor_late_fusion_multiscale as ms
from cmva_extractor_late_fusion import CMVABlocks
from cmva_extractor_late_fusion_multiscale import CMVALateFusionExtractorMultiscale

REPO = Path(__file__).resolve().parents[1]
SR, HOP = 22050, 512
LINEAR_BLOCKS = ("low_scalar", "timbre", "harmony", "rhythm")


def synthetic_blocks(T=1200, seed=0):
    rng = np.random.default_rng(seed)
    times = np.arange(T) * HOP / SR
    blocks = {
        "energy": rng.standard_normal((T, 7)),
        "timbre": rng.standard_normal((T, 13)),
        "harmony": rng.standard_normal((T, 12)),
        "rhythm": rng.standard_normal((T, 8)),
    }
    return CMVABlocks(times=times, blocks=blocks)


def extractor():
    return CMVALateFusionExtractorMultiscale(sr=SR, hop_length=HOP)


# --- Ventanas y solapamiento -------------------------------------------

def test_window_frames_and_stride_match_arithmetic():
    specs = {s.window_seconds: s for s in extractor().make_multiscale_specs(stride_ratio=0.25)}
    assert specs[1.0].win_frames == 43 and specs[1.0].stride_frames == 11
    assert specs[8.0].win_frames == 345 and specs[8.0].stride_frames == 86


def test_stride_ratio_one_gives_non_overlapping_windows():
    for spec in extractor().make_multiscale_specs(stride_ratio=1.0):
        assert spec.stride_frames == spec.win_frames


# --- HSIC normalizado y error explícito para n pequeño ------------------

def test_hsic_raises_on_fewer_than_four_samples():
    with pytest.raises(ValueError):
        ms._hsic(np.arange(3.0), np.arange(3.0))


def test_nhsic_is_one_on_self_and_bounded():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(80)
    y = rng.standard_normal(80)
    assert ms._nhsic(x, x) == pytest.approx(1.0, abs=1e-9)
    assert 0.0 <= ms._nhsic(x, y) <= 1.0


def test_nhsic_is_scale_invariant_and_detects_dependence():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(150)
    y = np.sin(3 * x) + 0.1 * rng.standard_normal(150)
    z = rng.standard_normal(150)
    assert ms._nhsic(10 * x, y) == pytest.approx(ms._nhsic(x, y), rel=1e-9)
    assert ms._nhsic(x, y) > ms._nhsic(x, z)


# --- KSG con empates conjuntos ----------------------------------------

def _tied_pair(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(60)
    y = 0.8 * x + 0.6 * rng.standard_normal(60)
    x[:20] = 0.0  # ventanas silenciosas en ambos marginales
    y[:20] = 0.0
    return x, y


def test_ksg_is_finite_with_joint_ties():
    x, y = _tied_pair()
    assert np.isfinite(ms._ksg_mi(x, y, k=3, seed=0))


def test_ksg_is_deterministic_for_fixed_seed():
    x, y = _tied_pair()
    assert ms._ksg_mi(x, y, k=3, seed=7) == ms._ksg_mi(x, y, k=3, seed=7)


def test_ksg_orders_dependence_above_independence():  # sanidad
    rng = np.random.default_rng(3)
    x = rng.standard_normal(200)
    y_dep = x + 0.3 * rng.standard_normal(200)
    y_ind = rng.standard_normal(200)
    assert ms._ksg_mi(x, y_dep, k=3, seed=0) > ms._ksg_mi(x, y_ind, k=3, seed=0)


# --- La bandera linear_methods controla el RV --------------------------

def test_rv_not_computed_unless_requested():
    ext = extractor()
    mstats = ext.multiscale_windowed_stats(synthetic_blocks(), windows_s=(1.0,), stride_ratio=0.25)
    dep = ext.multiscale_dependence(
        mstats, linear_methods=("pearson", "spearman"), nonlinear_methods=(), blocks_order=LINEAR_BLOCKS
    )
    for scale in dep.linear_cross:
        assert "rv" not in dep.linear_cross[scale]


def test_rv_computed_when_requested():
    ext = extractor()
    mstats = ext.multiscale_windowed_stats(synthetic_blocks(), windows_s=(1.0,), stride_ratio=0.25)
    dep = ext.multiscale_dependence(
        mstats, linear_methods=("pearson", "rv"), nonlinear_methods=(), blocks_order=LINEAR_BLOCKS
    )
    for scale in dep.linear_cross:
        assert "rv" in dep.linear_cross[scale]


# --- Ruta multiescala ----------------------------------------------

def test_nonlinear_cross_uses_nhsic_when_requested():
    ext = extractor()
    mstats = ext.multiscale_windowed_stats(synthetic_blocks(), windows_s=(1.0,), stride_ratio=0.25)
    dep = ext.multiscale_dependence(
        mstats, linear_methods=(), nonlinear_methods=("nhsic",), blocks_order=LINEAR_BLOCKS
    )
    scale = next(iter(dep.nonlinear_cross))
    M = dep.nonlinear_cross[scale]["nhsic"]
    off = M[~np.eye(M.shape[0], dtype=bool)]
    assert np.all((off >= 0.0) & (off <= 1.0))


# --- MI sin scipy debe fallar, no devolver NaN silenciosamente --------

def test_mi_without_scipy_raises(monkeypatch):
    ext = extractor()
    mstats = ext.multiscale_windowed_stats(synthetic_blocks(), windows_s=(1.0,), stride_ratio=0.25)
    monkeypatch.setattr(ms, "_SCIPY_OK", False)
    with pytest.raises(ImportError):
        ext.multiscale_dependence(
            mstats, linear_methods=(), nonlinear_methods=("mi",), blocks_order=LINEAR_BLOCKS
        )


# --- Escalas con menos de 4 ventanas dan NaN, no 0 ------------------

def test_scale_with_fewer_than_four_windows_is_nan():
    ext = extractor()
    mstats = ext.multiscale_windowed_stats(synthetic_blocks(T=120), windows_s=(2.0,), stride_ratio=0.25)
    dep = ext.multiscale_dependence(
        mstats, linear_methods=("pearson",), nonlinear_methods=("hsic", "dcor"), blocks_order=LINEAR_BLOCKS
    )
    scale = next(iter(dep.nonlinear_cross))
    assert np.isnan(dep.nonlinear_cross[scale]["hsic"]).all()


# --- Los scripts -------------------------------------------

def test_run_script_has_no_hardcoded_windows_path():
    src = (REPO / "run_late_fusion_novelty.py").read_text(encoding="utf-8")
    assert "D:/" not in src and "D:\\" not in src


def test_run_script_requests_rv_and_nhsic():
    src = (REPO / "run_late_fusion_novelty.py").read_text(encoding="utf-8")
    assert '"rv"' in src
    assert '"nhsic"' in src
