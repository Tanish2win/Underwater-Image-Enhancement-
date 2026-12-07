"""Local UIEB enhancement/evaluation runner."""
import argparse
import random
import time
from pathlib import Path

import cv2
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.uie_fusion import fusion, fusion_plus, noise_sigma, a_star_error

EXTS = {".png", ".jpg", ".jpeg"}


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def get_pairs(raw_dir, ref_dir):
    raw = {p.name: p for p in Path(raw_dir).iterdir()
           if p.is_file() and p.suffix.lower() in EXTS}
    ref = {p.name: p for p in Path(ref_dir).iterdir()
           if p.is_file() and p.suffix.lower() in EXTS}
    return [(n, raw[n], ref[n]) for n in sorted(raw.keys() & ref.keys())]


def score(pairs, method):
    rows = []
    for name, raw_path, ref_path in pairs:
        raw, ref = read_image(raw_path), read_image(ref_path)
        if raw.shape[:2] != ref.shape[:2]:
            ref = cv2.resize(ref, (raw.shape[1], raw.shape[0]),
                             interpolation=cv2.INTER_AREA)
        start = time.perf_counter()
        out = method(raw)
        elapsed = (time.perf_counter() - start) * 1000
        rows.append({
            "filename": name,
            "PSNR": peak_signal_noise_ratio(ref, out, data_range=255),
            "SSIM": structural_similarity(ref, out, channel_axis=2, data_range=255),
            "a_err": a_star_error(out, ref),
            "noise_ratio": noise_sigma(out) / (noise_sigma(raw) + 1e-6),
            "runtime_ms": elapsed,
        })
    return pd.DataFrame(rows)


def evaluate(raw_dir, ref_dir, output_dir):
    pairs = get_pairs(raw_dir, ref_dir)
    if len(pairs) < 2:
        raise SystemExit("At least two matching raw/reference image pairs are required.")
    random.Random(2026).shuffle(pairs)
    cut = int(0.80 * len(pairs))
    validation, test = pairs[:cut], pairs[cut:]
    val = validation[:min(80, len(validation))]
    if not val or not test:
        raise SystemExit("Could not create non-empty validation and test subsets.")

    # Notebook's first-stage colour search (validation pairs only).
    rows = []
    for alpha in (1.0, 0.7, 0.4):
        for strength in (1.0, 0.7, 0.4):
            m = score(val, lambda im, a=alpha, s=strength:
                      fusion_plus(im, alpha=a, strength=s))
            rows.append({"alpha": alpha, "strength": strength,
                         "PSNR": m.PSNR.mean(), "SSIM": m.SSIM.mean()})
    stage1 = pd.DataFrame(rows)
    stage1["rank"] = stage1.PSNR.rank(ascending=False) + stage1.SSIM.rank(ascending=False)
    best = stage1.sort_values("rank").iloc[0]
    alpha, strength = float(best.alpha), float(best.strength)

    # Notebook's second-stage denoising/sharpening search.
    rows = []
    for dn in (0, 3, 6):
        for sharp in (1.0, 0.6):
            m = score(val, lambda im, d=dn, sh=sharp:
                      fusion_plus(im, alpha, strength, dn=d, sharp=sh))
            rows.append({"dn": dn, "sharp": sharp,
                         "PSNR": m.PSNR.mean(), "SSIM": m.SSIM.mean()})
    stage2 = pd.DataFrame(rows)
    stage2["rank"] = stage2.PSNR.rank(ascending=False) + stage2.SSIM.rank(ascending=False)
    best2 = stage2.sort_values("rank").iloc[0]
    params = {"alpha": alpha, "strength": strength,
              "dn": int(best2.dn), "sharp": float(best2.sharp)}

    # Only now evaluate the untouched held-out test subset.
    baseline = score(test, fusion).assign(method="Baseline Fusion")
    plus = score(test, lambda im: fusion_plus(im, **params)).assign(method="FusionPlus")
    result = pd.concat([baseline, plus], ignore_index=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "test_metrics_per_image.csv", index=False)
    stage1.to_csv(output_dir / "validation_colour_search.csv", index=False)
    stage2.to_csv(output_dir / "validation_denoise_sharpen_search.csv", index=False)
    pd.DataFrame([params]).to_csv(output_dir / "selected_parameters.csv", index=False)
    summary = result.groupby("method")[["PSNR", "SSIM", "a_err",
                                        "noise_ratio", "runtime_ms"]].mean()
    summary.to_csv(output_dir / "test_metrics_summary.csv")
    print(f"Matched pairs: {len(pairs)} | Validation: {len(validation)} | Test: {len(test)}")
    print("Selected validation parameters:", params)
    print(summary.round(4).to_string())


def enhance(raw_dir, output_dir, method):
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    files = sorted(p for p in raw_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No image files found in {raw_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    fn = fusion if method == "baseline" else fusion_plus
    for i, path in enumerate(files, 1):
        out = fn(read_image(path))
        if not cv2.imwrite(str(output_dir / path.name), out):
            raise RuntimeError(f"Could not save {path.name}")
        print(f"[{i}/{len(files)}] {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["enhance", "evaluate"], required=True)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--method", choices=["baseline", "fusionplus"],
                        default="fusionplus")
    args = parser.parse_args()
    if args.mode == "enhance":
        enhance(args.raw_dir, args.output_dir, args.method)
    else:
        if args.reference_dir is None:
            parser.error("--reference-dir is required for evaluation")
        evaluate(args.raw_dir, args.reference_dir, args.output_dir)


if __name__ == "__main__":
    main()
