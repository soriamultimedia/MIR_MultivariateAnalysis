

# cmva_extractor_late_fusion_multiscale.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from cmva_extractor_late_fusion import (
    Array,
    CMVABlocks,
    CMVALateFusionExtractor as _BaseExtractor,
)

try:
    from scipy.special import digamma as _digamma
    from scipy.spatial import cKDTree as _cKDTree
    _SCIPY_OK = True
except Exception:
    _SCIPY_OK = False
    _digamma = None
    _cKDTree = None


@dataclass(frozen=True)
class WindowSpec:
    window_seconds: float
    stride_ratio: float
    win_frames: int
    stride_frames: int
    label: str


@dataclass(frozen=True)
class WindowedBlockStats:
    block: str
    times: Array  # (Nw,)
    stats: Dict[str, Array]  # each (Nw, d)
    channel_names: Optional[List[str]] = None

    def get(self, stat: str) -> Array:
        if stat not in self.stats:
            raise KeyError(f"Stat '{stat}' not available. Available: {sorted(self.stats.keys())}")
        return self.stats[stat]


@dataclass(frozen=True)
class MultiscaleStats:
    specs: List[WindowSpec]
    by_scale: Dict[str, Dict[str, WindowedBlockStats]]  # scale_label -> block -> stats


@dataclass(frozen=True)
class MultiscaleDependence:
    linear_within: Dict[str, Dict[str, Dict[str, Array]]]     # scale -> block -> measure -> (d,d)
    linear_cross: Dict[str, Dict[str, Array]]                 # scale -> measure -> (B,B)
    nonlinear_within: Dict[str, Dict[str, Dict[str, Array]]]  # scale -> block -> measure -> (d,d)
    nonlinear_cross: Dict[str, Dict[str, Array]]              # scale -> measure -> (B,B)
    blocks_order: List[str]


@dataclass(frozen=True)
class MultiscaleAnalysis:
    stats: MultiscaleStats
    dependence: MultiscaleDependence


def _safe_corrcoef(X: Array) -> Array:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("Expected 2D array for correlation.")
    std = X.std(axis=0, ddof=1)
    keep = std > 0
    out = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    if keep.sum() <= 1:
        np.fill_diagonal(out, 1.0)
        return out
    C = np.corrcoef(X[:, keep], rowvar=False)
    out[np.ix_(keep, keep)] = C
    np.fill_diagonal(out, 1.0)
    return out


def _rank_1d(a: Array) -> Array:
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)

    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            avg = 0.5 * (i + j)
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _rankdata_2d(X: Array) -> Array:
    X = np.asarray(X)
    R = np.empty_like(X, dtype=np.float64)
    for k in range(X.shape[1]):
        R[:, k] = _rank_1d(X[:, k])
    return R


def _rv_coefficient(X: Array, Y: Array) -> float:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)

    Sxx = (X.T @ X) / max(1, (X.shape[0] - 1))
    Syy = (Y.T @ Y) / max(1, (Y.shape[0] - 1))
    Sxy = (X.T @ Y) / max(1, (X.shape[0] - 1))

    num = np.trace(Sxy @ Sxy.T)
    den = np.sqrt(np.trace(Sxx @ Sxx) * np.trace(Syy @ Syy))
    if den <= 0:
        return 0.0
    return float(num / den)


def _pairwise_distances(X: Array) -> Array:
    X = np.asarray(X, dtype=np.float64)
    G = np.sum(X * X, axis=1, keepdims=True)
    D2 = np.maximum(G - 2.0 * (X @ X.T) + G.T, 0.0)
    return np.sqrt(D2)


def _double_center(D: Array) -> Array:
    D = np.asarray(D, dtype=np.float64)
    row_mean = D.mean(axis=1, keepdims=True)
    col_mean = D.mean(axis=0, keepdims=True)
    grand = D.mean()
    return D - row_mean - col_mean + grand


def _dcor(X: Array, Y: Array) -> float:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]

    Dx = _double_center(_pairwise_distances(X))
    Dy = _double_center(_pairwise_distances(Y))

    dcov2 = np.mean(Dx * Dy)
    dvarx = np.mean(Dx * Dx)
    dvary = np.mean(Dy * Dy)
    if dvarx <= 0 or dvary <= 0:
        return 0.0
    return float(np.sqrt(dcov2) / np.sqrt(np.sqrt(dvarx) * np.sqrt(dvary)))


def _median_heuristic_sigma(X: Array, eps: float = 1e-12) -> float:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    D = _pairwise_distances(X)
    tri = D[np.triu_indices(D.shape[0], k=1)]
    m = np.median(tri) if tri.size else 1.0
    return float(max(m, eps))


def _rbf_kernel(X: Array, sigma: Optional[float] = None) -> Array:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if sigma is None:
        sigma = _median_heuristic_sigma(X)
    D = _pairwise_distances(X)
    K = np.exp(-(D ** 2) / (2.0 * (sigma ** 2)))
    return K


def _hsic(X: Array, Y: Array, sigma_x: Optional[float] = None, sigma_y: Optional[float] = None) -> float:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    n = X.shape[0]
    if n < 4:
        raise ValueError(f"HSIC needs at least 4 samples, got {n}")

    K = _rbf_kernel(X, sigma=sigma_x)
    L = _rbf_kernel(Y, sigma=sigma_y)
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Lc = H @ L @ H
    hsic = np.trace(Kc @ Lc) / (n - 1) ** 2
    return float(hsic)


def _nhsic(X: Array, Y: Array, sigma_x: Optional[float] = None, sigma_y: Optional[float] = None) -> float:
    # HSIC normalizado: HSIC(X,Y) / sqrt(HSIC(X,X) HSIC(Y,Y)), acotado en [0, 1].
    hxy = _hsic(X, Y, sigma_x, sigma_y)
    hxx = _hsic(X, X, sigma_x, sigma_x)
    hyy = _hsic(Y, Y, sigma_y, sigma_y)
    den = np.sqrt(hxx * hyy)
    if den <= 0:
        return 0.0
    return float(hxy / den)


def _ksg_mi(X: Array, Y: Array, k: int = 3, jitter: float = 1e-10, seed: int = 0) -> float:
    if not _SCIPY_OK:
        raise ImportError("SciPy is required for KSG MI (scipy.spatial.cKDTree, scipy.special.digamma).")
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    n = X.shape[0]
    if n <= k + 1:
        return 0.0

    # Desempate: sin ruido, los empates conjuntos dan distancia 0 y conteos -1.
    rng = np.random.default_rng(seed)
    X = X + jitter * np.maximum(X.std(axis=0, keepdims=True), 1e-12) * rng.standard_normal(X.shape)
    Y = Y + jitter * np.maximum(Y.std(axis=0, keepdims=True), 1e-12) * rng.standard_normal(Y.shape)

    XY = np.concatenate([X, Y], axis=1)

    tree_xy = _cKDTree(XY)
    tree_x = _cKDTree(X)
    tree_y = _cKDTree(Y)

    dists, _ = tree_xy.query(XY, k=k + 1, p=np.inf)
    eps_k = np.nextafter(dists[:, k], -np.inf)  # radio estrictamente menor que la distancia k-ésima

    nx = np.array([len(tree_x.query_ball_point(X[i], r=eps_k[i], p=np.inf)) - 1 for i in range(n)], dtype=np.int64)
    ny = np.array([len(tree_y.query_ball_point(Y[i], r=eps_k[i], p=np.inf)) - 1 for i in range(n)], dtype=np.int64)

    mi = _digamma(k) + _digamma(n) - np.mean(_digamma(nx + 1) + _digamma(ny + 1))
    return float(mi)


class CMVALateFusionExtractorMultiscale(_BaseExtractor):
    def make_multiscale_specs(
        self,
        windows_s: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
        stride_ratio: float = 0.25,
        min_frames: int = 8,
    ) -> List[WindowSpec]:
        specs: List[WindowSpec] = []
        for w in windows_s:
            win_frames = int(round((w * self.sr) / self.hop_length))
            win_frames = max(min_frames, win_frames)
            stride_frames = max(1, int(round(win_frames * stride_ratio)))
            label = f"w{w:.2f}s_s{stride_ratio:.2f}"
            specs.append(WindowSpec(w, stride_ratio, win_frames, stride_frames, label))
        return specs

    def _as_blocks_dict(self, blocks: CMVABlocks) -> Dict[str, Array]:
        if hasattr(blocks, "blocks"):
            return dict(blocks.blocks)
        out: Dict[str, Array] = {}
        for k in ("energy", "timbre", "harmony", "rhythm"):
            if hasattr(blocks, k):
                out[k] = getattr(blocks, k)
        if not out:
            raise ValueError("Could not find block matrices in CMVABlocks.")
        return out

    def _window_slices(self, T: int, win_frames: int, stride_frames: int) -> List[slice]:
        if T < win_frames:
            return []
        starts = np.arange(0, T - win_frames + 1, stride_frames, dtype=np.int64)
        return [slice(int(s), int(s + win_frames)) for s in starts]

    def _compute_window_stats(
        self,
        X: Array,
        slices: Sequence[slice],
        stat_names: Sequence[str],
    ) -> Dict[str, Array]:
        X = np.asarray(X, dtype=np.float64)
        d = X.shape[1]
        out: Dict[str, Array] = {s: np.zeros((len(slices), d), dtype=np.float64) for s in stat_names}

        for i, sl in enumerate(slices):
            W = X[sl]
            if W.shape[0] < 2:
                for s in stat_names:
                    out[s][i] = W.mean(axis=0) if W.shape[0] else 0.0
                continue

            if "mean" in out:
                out["mean"][i] = W.mean(axis=0)
            if "std" in out:
                out["std"][i] = W.std(axis=0)
            if "median" in out:
                out["median"][i] = np.median(W, axis=0)
            if "iqr" in out:
                q75 = np.percentile(W, 75, axis=0)
                q25 = np.percentile(W, 25, axis=0)
                out["iqr"][i] = q75 - q25
            if "slope" in out:
                t = np.arange(W.shape[0], dtype=np.float64)
                t = t - t.mean()
                den = np.sum(t * t)
                if den <= 0:
                    out["slope"][i] = 0.0
                else:
                    out["slope"][i] = (t[:, None] * W).sum(axis=0) / den
            if "diff_mean" in out:
                out["diff_mean"][i] = np.mean(np.abs(np.diff(W, axis=0)), axis=0)

        return out

    def multiscale_windowed_stats(
        self,
        blocks: CMVABlocks,
        windows_s: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
        stride_ratio: float = 0.25,
        stat_names: Sequence[str] = ("mean", "std", "median", "iqr", "slope", "diff_mean"),
        blocks_order: Sequence[str] = ("energy", "timbre", "harmony", "rhythm"),
        add_low_scalar_alias: bool = True,
        low_scalar_sources: Sequence[str] = ("energy",),
        low_scalar_name: str = "low_scalar",
    ) -> MultiscaleStats:
        specs = self.make_multiscale_specs(windows_s=windows_s, stride_ratio=stride_ratio)
        blocks_dict = self._as_blocks_dict(blocks)
        T = blocks.times.shape[0]
        by_scale: Dict[str, Dict[str, WindowedBlockStats]] = {}

        for spec in specs:
            slices = self._window_slices(T=T, win_frames=spec.win_frames, stride_frames=spec.stride_frames)
            if not slices:
                continue
            centers = np.array([sl.start + (spec.win_frames // 2) for sl in slices], dtype=np.int64)
            times = blocks.times[centers].astype(np.float64, copy=False)

            scale_pack: Dict[str, WindowedBlockStats] = {}
            for b in blocks_order:
                if b not in blocks_dict:
                    continue
                X = blocks_dict[b]
                stats = self._compute_window_stats(X=X, slices=slices, stat_names=stat_names)
                scale_pack[b] = WindowedBlockStats(block=b, times=times, stats=stats)

            if add_low_scalar_alias:
                mats = [blocks_dict[s] for s in low_scalar_sources if s in blocks_dict]
                if mats:
                    Xls = np.concatenate(mats, axis=1)
                    stats = self._compute_window_stats(X=Xls, slices=slices, stat_names=stat_names)
                    scale_pack[low_scalar_name] = WindowedBlockStats(block=low_scalar_name, times=times, stats=stats)

            by_scale[spec.label] = scale_pack

        return MultiscaleStats(specs=specs, by_scale=by_scale)

    def multiscale_dependence(
        self,
        mstats: MultiscaleStats,
        represent_stat: str = "mean",
        linear_methods: Sequence[str] = ("pearson", "spearman"),
        nonlinear_methods: Sequence[str] = ("dcor", "nhsic", "mi"),
        mi_k: int = 3,
        blocks_order: Sequence[str] = ("low_scalar", "timbre", "harmony", "rhythm"),
    ) -> MultiscaleDependence:
        linear_within: Dict[str, Dict[str, Dict[str, Array]]] = {}
        linear_cross: Dict[str, Dict[str, Array]] = {}
        nonlinear_within: Dict[str, Dict[str, Dict[str, Array]]] = {}
        nonlinear_cross: Dict[str, Dict[str, Array]] = {}

        blocks_order = list(blocks_order)
        if "mi" in nonlinear_methods and not _SCIPY_OK:
            raise ImportError("nonlinear_methods incluye 'mi', que requiere SciPy.")

        for scale, pack in mstats.by_scale.items():
            present_blocks = [b for b in blocks_order if b in pack]
            B = len(present_blocks)

            linear_within[scale] = {}
            nonlinear_within[scale] = {}

            Xrep: Dict[str, Array] = {}
            for b in present_blocks:
                X = pack[b].get(represent_stat)
                Xrep[b] = np.asarray(X, dtype=np.float64)

            # Con menos de 4 ventanas ninguna medida es estimable; se marca NaN, no 0.
            n_windows = Xrep[present_blocks[0]].shape[0] if present_blocks else 0
            if n_windows < 4:
                linear_within[scale] = {
                    b: {m: np.full((Xrep[b].shape[1],) * 2, np.nan) for m in linear_methods if m in ("pearson", "spearman")}
                    for b in present_blocks
                }
                nonlinear_within[scale] = {
                    b: {m: np.full((Xrep[b].shape[1],) * 2, np.nan) for m in nonlinear_methods if m in ("dcor", "hsic", "nhsic", "mi")}
                    for b in present_blocks
                }
                linear_cross[scale] = {"rv": np.full((B, B), np.nan)} if "rv" in linear_methods else {}
                nonlinear_cross[scale] = {m: np.full((B, B), np.nan) for m in nonlinear_methods if m in ("dcor", "hsic", "nhsic", "mi")}
                continue

            for b in present_blocks:
                X = Xrep[b]
                linear_within[scale][b] = {}
                nonlinear_within[scale][b] = {}

                if "pearson" in linear_methods:
                    linear_within[scale][b]["pearson"] = _safe_corrcoef(X)

                if "spearman" in linear_methods:
                    R = _rankdata_2d(X)
                    linear_within[scale][b]["spearman"] = _safe_corrcoef(R)

                d = X.shape[1]
                if any(m in nonlinear_methods for m in ("dcor", "hsic", "nhsic", "mi")):
                    if "dcor" in nonlinear_methods:
                        M = np.zeros((d, d), dtype=np.float64)
                        for i in range(d):
                            M[i, i] = 1.0
                            for j in range(i + 1, d):
                                v = _dcor(X[:, i], X[:, j])
                                M[i, j] = v
                                M[j, i] = v
                        nonlinear_within[scale][b]["dcor"] = M

                    if "hsic" in nonlinear_methods:
                        M = np.zeros((d, d), dtype=np.float64)
                        for i in range(d):
                            for j in range(d):
                                M[i, j] = _hsic(X[:, i], X[:, j])
                        nonlinear_within[scale][b]["hsic"] = M

                    if "nhsic" in nonlinear_methods:
                        M = np.zeros((d, d), dtype=np.float64)
                        for i in range(d):
                            for j in range(d):
                                M[i, j] = _nhsic(X[:, i], X[:, j])
                        nonlinear_within[scale][b]["nhsic"] = M

                    if "mi" in nonlinear_methods:
                        if not _SCIPY_OK:
                            raise ImportError("SciPy requerido para 'mi'.")
                        else:
                            M = np.zeros((d, d), dtype=np.float64)
                            for i in range(d):
                                for j in range(d):
                                    if i == j:
                                        M[i, j] = 0.0
                                    else:
                                        M[i, j] = _ksg_mi(X[:, i], X[:, j], k=mi_k)
                            nonlinear_within[scale][b]["mi"] = M

            linear_cross[scale] = {}
            nonlinear_cross[scale] = {}

            if "rv" in linear_methods:
                RV = np.zeros((B, B), dtype=np.float64)
                for i in range(B):
                    RV[i, i] = 1.0
                    for j in range(i + 1, B):
                        v = _rv_coefficient(Xrep[present_blocks[i]], Xrep[present_blocks[j]])
                        RV[i, j] = v
                        RV[j, i] = v
                linear_cross[scale]["rv"] = RV

            if "dcor" in nonlinear_methods:
                M = np.zeros((B, B), dtype=np.float64)
                for i in range(B):
                    M[i, i] = 1.0
                    for j in range(i + 1, B):
                        v = _dcor(Xrep[present_blocks[i]], Xrep[present_blocks[j]])
                        M[i, j] = v
                        M[j, i] = v
                nonlinear_cross[scale]["dcor"] = M

            if "hsic" in nonlinear_methods:
                M = np.zeros((B, B), dtype=np.float64)
                for i in range(B):
                    for j in range(B):
                        M[i, j] = _hsic(Xrep[present_blocks[i]], Xrep[present_blocks[j]])
                nonlinear_cross[scale]["hsic"] = M

            if "nhsic" in nonlinear_methods:
                M = np.zeros((B, B), dtype=np.float64)
                for i in range(B):
                    for j in range(B):
                        M[i, j] = _nhsic(Xrep[present_blocks[i]], Xrep[present_blocks[j]])
                nonlinear_cross[scale]["nhsic"] = M

            if "mi" in nonlinear_methods:
                if not _SCIPY_OK:
                    raise ImportError("SciPy requerido para 'mi'.")
                else:
                    M = np.zeros((B, B), dtype=np.float64)
                    for i in range(B):
                        for j in range(B):
                            if i == j:
                                M[i, j] = 0.0
                            else:
                                M[i, j] = _ksg_mi(Xrep[present_blocks[i]], Xrep[present_blocks[j]], k=mi_k)
                    nonlinear_cross[scale]["mi"] = M

        return MultiscaleDependence(
            linear_within=linear_within,
            linear_cross=linear_cross,
            nonlinear_within=nonlinear_within,
            nonlinear_cross=nonlinear_cross,
            blocks_order=list(blocks_order),
        )

    def multiscale_analysis(
        self,
        blocks: CMVABlocks,
        windows_s: Sequence[float] = (1.0, 2.0, 4.0, 8.0),
        stride_ratio: float = 0.25,
        stat_names: Sequence[str] = ("mean", "std", "median", "iqr", "slope", "diff_mean"),
        represent_stat: str = "mean",
        linear_methods: Sequence[str] = ("pearson", "spearman"),
        nonlinear_methods: Sequence[str] = ("dcor", "nhsic", "mi"),
        mi_k: int = 3,
        blocks_order: Sequence[str] = ("low_scalar", "timbre", "harmony", "rhythm"),
    ) -> MultiscaleAnalysis:
        mstats = self.multiscale_windowed_stats(
            blocks=blocks,
            windows_s=windows_s,
            stride_ratio=stride_ratio,
            stat_names=stat_names,
            add_low_scalar_alias=True,
            low_scalar_sources=("energy",),
            low_scalar_name="low_scalar",
        )
        dep = self.multiscale_dependence(
            mstats=mstats,
            represent_stat=represent_stat,
            linear_methods=linear_methods,
            nonlinear_methods=nonlinear_methods,
            mi_k=mi_k,
            blocks_order=blocks_order,
        )
        return MultiscaleAnalysis(stats=mstats, dependence=dep)
