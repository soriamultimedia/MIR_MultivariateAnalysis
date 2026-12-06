"""RECONSTRUCCIÓN MÍNIMA, NO ES EL MÓDULO ORIGINAL.

El archivo `cmva_extractor_late_fusion.py` no estaba en la entrega del autor.
Este módulo implementa sólo la interfaz que usan
`cmva_extractor_late_fusion_multiscale.py` y `run_late_fusion_novelty.py`,
siguiendo las secciones 3.1 a 3.3 del informe.

Diferencia importante: el informe describe un pipeline basado en librosa. Esta
reconstrucción usa sólo numpy y scipy, para que se ejecute sin librosa. Los
descriptores son aproximaciones de los de librosa, no sus valores exactos.
Las dimensiones de bloque sí coinciden con el texto (escalares 7, MFCC 13,
chroma 12, mel 128).

Cada decisión que el texto no fija está marcada como SUPUESTO. Sustituir este
archivo por el original del autor antes de reportar cualquier resultado.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.io import wavfile

Array = np.ndarray


@dataclass(frozen=True)
class CMVABlocks:
    """Bloques alineados por frame. `times` son los centros de frame en segundos."""

    times: Array                 # (T,)
    blocks: Dict[str, Array]     # nombre -> (T, d_b)


@dataclass(frozen=True)
class LateFusionSSM:
    per_block: Dict[str, Array]  # nombre -> (T, T) afinidad por bloque
    fused_ssm: Array             # (T, T)
    weights: Dict[str, float]


def _pairwise_euclidean(X: Array) -> Array:
    G = np.sum(X * X, axis=1, keepdims=True)
    D2 = np.maximum(G - 2.0 * (X @ X.T) + G.T, 0.0)
    return np.sqrt(D2)


def _zscore_columns(X: Array, eps: float = 1e-12) -> Array:
    # Ecuación (9): z-score por columna, dentro de cada bloque.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / (sd + eps)


def _affinity_med_k(X: Array, k: int = 10) -> Array:
    # Ecuación (10): A = exp(-D/h). SUPUESTO: h es la mediana, sobre frames,
    # de la distancia al k-ésimo vecino (k = 10). El texto sólo dice "median k-NN distance".
    D = _pairwise_euclidean(X)
    np.fill_diagonal(D, np.inf)
    kth = np.partition(D, k - 1, axis=1)[:, k - 1]
    h = float(np.median(kth))
    if not np.isfinite(h) or h <= 0:
        h = float(np.median(D[np.isfinite(D)])) or 1.0
    A = np.exp(-D / h)
    np.fill_diagonal(A, 1.0)
    return A


def _load_mono(path: Union[str, pathlib.Path], sr: int) -> Array:
    """Lee un WAV con scipy y lo convierte a mono y a la frecuencia sr.

    SUPUESTO: sólo WAV. El texto no especifica el lector ni el downmix.
    """
    rate, y = wavfile.read(str(path))
    if np.issubdtype(y.dtype, np.integer):
        y = y.astype(np.float64) / max(1, np.iinfo(y.dtype).max)
    else:
        y = y.astype(np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)  # downmix a mono (no documentado en el texto)
    if rate != sr:
        g = math.gcd(int(rate), int(sr))
        y = signal.resample_poly(y, sr // g, rate // g)
    return y


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> Array:
    """Banco de filtros triangulares en escala mel (HTK). SUPUESTO: sin normalización de área."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size))
    for m in range(n_mels):
        lo, ce, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - lo) / (ce - lo + 1e-12)
        down = (hi - freqs) / (hi - ce + 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


class CMVALateFusionExtractor:
    """Extracción de bloques y fusión tardía de SSM (reconstrucción)."""

    def __init__(
        self,
        sr: int = 22050,
        hop_length: int = 512,
        n_fft: int = 2048,
        n_mels: int = 128,
        mfcc_keep: int = 13,
        rhythm_lags: int = 8,
        tempogram_win: int = 384,
    ):
        self.sr = int(sr)
        self.hop_length = int(hop_length)
        self.n_fft = int(n_fft)
        self.n_mels = int(n_mels)
        self.mfcc_keep = int(mfcc_keep)
        # SUPUESTO: el texto no fija cuántos retardos del tempograma entran en el bloque de ritmo.
        self.rhythm_lags = int(rhythm_lags)
        # SUPUESTO: longitud de la ventana del tempograma, en frames.
        self.tempogram_win = int(tempogram_win)

    # ------------------------------------------------------------------ bloques
    def extract_blocks_from_file(self, path: Union[str, pathlib.Path]) -> CMVABlocks:
        y = _load_mono(path, self.sr)
        f, _, Z = signal.stft(
            y,
            fs=self.sr,
            window="hann",
            nperseg=self.n_fft,
            noverlap=self.n_fft - self.hop_length,
            boundary="zeros",
            padded=True,
        )
        S = np.abs(Z)  # (F, T), con centro de frame en t * hop
        P = S ** 2
        T = S.shape[1]

        # Energía: ecuación (5). Frames de tiempo, para que el RMS no dependa de la escala de la STFT.
        yp = np.pad(y, (self.n_fft // 2, self.n_fft // 2))
        need = (T - 1) * self.hop_length + self.n_fft
        yp = np.pad(yp, (0, max(0, need - yp.size)))
        frames = np.lib.stride_tricks.sliding_window_view(yp, self.n_fft)[:: self.hop_length][:T]
        rms = np.sqrt(np.mean(frames ** 2, axis=1))

        # Mel y log-mel con referencia al máximo global del archivo (como en el texto).
        mel_power = _mel_filterbank(self.sr, self.n_fft, self.n_mels) @ P
        logmel = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
        logmel -= logmel.max()

        onset = np.maximum(0.0, np.diff(logmel, axis=1, prepend=logmel[:, :1])).mean(axis=0)
        centroid = (f[:, None] * S).sum(axis=0) / (S.sum(axis=0) + 1e-12)
        bandwidth = np.sqrt(((f[:, None] - centroid[None, :]) ** 2 * S).sum(axis=0) / (S.sum(axis=0) + 1e-12))
        cum = np.cumsum(S, axis=0)
        rolloff = f[np.argmax(cum >= 0.85 * cum[-1:, :], axis=0)]
        flatness = np.exp(np.mean(np.log(S + 1e-10), axis=0)) / (np.mean(S, axis=0) + 1e-10)
        energy = np.column_stack([rms, np.log(rms + 1e-10), onset, centroid, bandwidth, rolloff, flatness])

        timbre = dct(logmel, type=2, norm="ortho", axis=0)[: self.mfcc_keep].T  # MFCC

        # Chroma: cada bin de la STFT se asigna a una de 12 clases de tono (A4 = 440 Hz).
        pc = np.full(f.size, -1, dtype=int)
        valid = f > 0
        pc[valid] = np.round(12.0 * np.log2(f[valid] / 440.0) + 69).astype(int) % 12
        M = np.zeros((12, f.size))
        for k in np.where(valid)[0]:
            M[pc[k], k] = 1.0
        chroma = M @ P
        chroma /= np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-12
        harmony = chroma.T

        # Ritmo: autocorrelación normalizada de la envolvente de onset en ventana centrada (SUPUESTO).
        half = self.tempogram_win // 2
        env = np.pad(onset, (half, half))
        rhythm = np.zeros((T, self.rhythm_lags))
        for t in range(T):
            w = env[t : t + self.tempogram_win]
            w = w - w.mean()
            den = float(np.dot(w, w)) + 1e-12
            for lag in range(1, self.rhythm_lags + 1):
                rhythm[t, lag - 1] = float(np.dot(w[:-lag], w[lag:])) / den

        times = np.arange(T) * self.hop_length / self.sr
        blocks = {
            "energy": energy,
            "timbre": timbre,
            "harmony": harmony,
            "rhythm": rhythm,
            "mel": logmel.T,
        }
        return CMVABlocks(times=times.astype(np.float64), blocks=blocks)

    # ------------------------------------------------------------- SSM y fusión
    def late_fusion_ssm(
        self,
        blocks: CMVABlocks,
        fusion_method: str = "weighted_sum",
        weights: Optional[Dict[str, float]] = None,
        mode: str = "affinity",
        bandwidth: str = "med_k_scalar",
    ) -> LateFusionSSM:
        if fusion_method != "weighted_sum":
            raise NotImplementedError("Sólo weighted_sum está en esta reconstrucción.")
        if mode != "affinity" or bandwidth != "med_k_scalar":
            raise NotImplementedError("Sólo affinity con med_k_scalar está en esta reconstrucción.")
        if weights is None:
            raise ValueError("weights es obligatorio para weighted_sum.")

        total = float(sum(weights.values()))
        w_norm = {b: float(w) / total for b, w in weights.items()}  # ecuación (11): suma 1

        per_block: Dict[str, Array] = {}
        fused = None
        for b, w in w_norm.items():
            X = _zscore_columns(np.asarray(blocks.blocks[b], dtype=np.float64))
            A = _affinity_med_k(X)
            per_block[b] = A
            fused = w * A if fused is None else fused + w * A
        return LateFusionSSM(per_block=per_block, fused_ssm=fused, weights=w_norm)

    def novelty_curve_from_ssm(
        self, S: Array, kernel_size: int = 64, normalize: str = "zscore"
    ) -> Tuple[Array, Array]:
        """Curva de novedad (Foote) con kernel de tablero de ajedrez y ahusamiento gaussiano.

        kernel_size es el lado 2L del kernel. SUPUESTO: el ahusamiento es gaussiano
        con sigma = L/2; el texto sólo dice "Gaussian-tapered".
        """
        S = np.asarray(S, dtype=np.float64)
        T = S.shape[0]
        L = int(kernel_size) // 2
        idx = np.arange(2 * L) - L + 0.5
        taper = np.exp(-(idx[:, None] ** 2 + idx[None, :] ** 2) / (2.0 * (L / 2.0) ** 2))
        sign = np.where((np.arange(2 * L)[:, None] < L) == (np.arange(2 * L)[None, :] < L), 1.0, -1.0)
        K = sign * taper

        nov = np.zeros(T, dtype=np.float64)
        for t in range(L, T - L):
            nov[t] = float(np.sum(K * S[t - L : t + L, t - L : t + L]))

        valid = nov[L : T - L]
        if normalize == "zscore" and valid.size and valid.std() > 0:
            nov[L : T - L] = (valid - valid.mean()) / valid.std()
        return nov, K
