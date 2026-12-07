"""Classical underwater image enhancement using multi-scale fusion.
Transcribed from UIE_Fusion_Baseline (2).ipynb. Images use OpenCV BGR order.
"""
import cv2
import numpy as np


def red_compensation(image, alpha=1.0):
    b, g, r = cv2.split(image)
    r = r + alpha * (g.mean() - r.mean()) * (1.0 - r) * g
    return cv2.merge((b, g, np.clip(r, 0.0, 1.0)))


def gray_world(image, strength=1.0):
    means = image.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / (means + 1e-6)
    gains = 1.0 + strength * (gains - 1.0)
    return np.clip(image * gains, 0.0, 1.0)


def fusion_weights(image):
    gray = cv2.cvtColor(
        (np.clip(image, 0, 1) * 255).astype(np.uint8),
        cv2.COLOR_BGR2GRAY
    ).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    saturation = image.std(axis=2)
    exposure = np.exp(-((gray - 0.5) ** 2) / (2.0 * 0.25 ** 2))
    return lap + saturation + exposure + 1e-6


def gaussian_pyramid(image, levels):
    if levels < 1:
        raise ValueError("levels must be at least 1")
    pyramid = [image]
    for _ in range(levels - 1):
        if min(pyramid[-1].shape[:2]) < 2:
            break
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def laplacian_pyramid(image, levels):
    gaussian = gaussian_pyramid(image, levels)
    result = [
        gaussian[i] - cv2.pyrUp(
            gaussian[i + 1],
            dstsize=(gaussian[i].shape[1], gaussian[i].shape[0])
        )
        for i in range(len(gaussian) - 1)
    ]
    result.append(gaussian[-1])
    return result


def _fusion(inputs, levels=5):
    weights = [fusion_weights(im) for im in inputs]
    total = np.sum(weights, axis=0) + 1e-12
    weights = [w / total for w in weights]
    fused = None
    for im, weight in zip(inputs, weights):
        lp, gp = laplacian_pyramid(im, levels), gaussian_pyramid(weight, levels)
        blended = [l * w[..., None] for l, w in zip(lp, gp)]
        fused = blended if fused is None else [a + b for a, b in zip(fused, blended)]
    out = fused[-1]
    for i in range(len(fused) - 2, -1, -1):
        out = cv2.pyrUp(out, dstsize=(fused[i].shape[1], fused[i].shape[0])) + fused[i]
    return np.clip(out, 0.0, 1.0)


def _branches(image, alpha=1.0, strength=1.0, sharp=1.0):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a valid 3-channel BGR image.")
    f = gray_world(
        red_compensation(image.astype(np.float32) / 255.0, alpha),
        strength
    )
    lab = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).astype(np.float32) / 255.0
    sharpened = np.clip(
        f + sharp * (f - cv2.GaussianBlur(f, (0, 0), 3)),
        0.0, 1.0
    )
    return [contrast, sharpened]


def fusion(image, levels=5):
    """Baseline multi-scale fusion."""
    return (_fusion(_branches(image), levels) * 255.0).astype(np.uint8)


def fusion_plus(image, alpha=1.0, strength=1.0, dn=0, sharp=1.0, levels=5):
    """Adjustable FusionPlus; default settings match the baseline parameters."""
    if dn > 0:
        image = cv2.fastNlMeansDenoisingColored(image, None, dn, dn, 7, 21)
    return (
        _fusion(_branches(image, alpha, strength, sharp), levels) * 255.0
    ).astype(np.uint8)


def noise_sigma(image):
    """Notebook's rough high-frequency noise estimate; texture also affects it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    response = cv2.filter2D(gray, -1, kernel)
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    return float(
        np.sqrt(np.pi / 2) * np.abs(response[1:-1, 1:-1]).sum()
        / (6 * (w - 2) * (h - 2))
    )


def a_star_error(output, reference):
    a1 = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32).mean()
    a2 = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB)[..., 1].astype(np.float32).mean()
    return float(abs(a1 - a2))
