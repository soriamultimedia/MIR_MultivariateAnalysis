import argparse
from pathlib import Path

import numpy as np

from cmva_extractor_late_fusion import CMVALateFusionExtractor
from cmva_extractor_late_fusion_multiscale import CMVALateFusionExtractorMultiscale


def parse_args():
    p = argparse.ArgumentParser(description="CMVA: fusión tardía de SSM y dependencia multiescala.")
    p.add_argument("audio", type=Path, help="Archivo de audio, p. ej. FxMechanRhythm2.wav")
    p.add_argument("--sr", type=int, default=22050)
    p.add_argument("--hop", type=int, default=512)
    return p.parse_args()


def main():
    args = parse_args()

    # Fusión tardía de SSM y curva de novedad (sección 3.2 y 3.3 del informe).
    extractor = CMVALateFusionExtractor(sr=args.sr, hop_length=args.hop)
    blocks = extractor.extract_blocks_from_file(args.audio)

    lf = extractor.late_fusion_ssm(
        blocks,
        fusion_method="weighted_sum",
        weights={"timbre": 0.35, "harmony": 0.35, "rhythm": 0.20, "energy": 0.10},
        mode="affinity",
        bandwidth="med_k_scalar",
    )
    novelty, kernel = extractor.novelty_curve_from_ssm(lf.fused_ssm, kernel_size=64, normalize="zscore")
    print("Novedad: T =", novelty.shape[0], " pico en frame", int(np.argmax(novelty)))

    # Dependencia multiescala. Descriptiva: ventanas solapadas (stride 0.25).
    # Inferencia: ventanas no solapadas (stride 1.0), para no pseudorreplicar.
    ms = CMVALateFusionExtractorMultiscale(sr=args.sr, hop_length=args.hop)
    mblocks = ms.extract_blocks_from_file(args.audio)
    measures = dict(
        windows_s=(1.0, 2.0, 4.0, 8.0),
        represent_stat="mean",
        linear_methods=("pearson", "spearman", "rv"),
        nonlinear_methods=("dcor", "nhsic", "mi"),
        mi_k=3,
    )

    descriptive = ms.multiscale_analysis(mblocks, stride_ratio=0.25, **measures)
    inferential = ms.multiscale_analysis(mblocks, stride_ratio=1.0, **measures)

    for label, analysis in (("descriptivo, stride 0.25", descriptive), ("inferencia, stride 1.0", inferential)):
        print("\n==", label)
        for scale, pack in analysis.stats.by_scale.items():
            print("Escala:", scale)
            for b, wstats in pack.items():
                X = wstats.get("mean")
                print(f"  {b:>10s}: ventanas={X.shape[0]:4d}, dims={X.shape[1]:3d}")


if __name__ == "__main__":
    main()
