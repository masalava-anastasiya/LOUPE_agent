"""Shared test helpers."""

from pathlib import Path

import numpy as np


def write_pyramid_tiff(path: Path, rgb: np.ndarray, mpp: float = 0.25, downsamples=(1, 4, 16)) -> Path:
    """Write a tiled, multi-level RGB TIFF that OpenSlide's generic-tiff driver can open.

    Pillow cannot write tiled TIFFs (it silently writes strips), so tifffile is used.
    Lower levels are marked as reduced-resolution subfiles so OpenSlide sees a pyramid.
    """
    import tifffile

    res = 10000.0 / mpp  # pixels per cm
    with tifffile.TiffWriter(path) as tw:
        for ds in downsamples:
            tw.write(np.ascontiguousarray(rgb[::ds, ::ds]), tile=(256, 256), photometric="rgb",
                     resolution=(res / ds, res / ds), resolutionunit="CENTIMETER",
                     subfiletype=0 if ds == 1 else 1)
    return path


class HashConch:
    """MockConch variant with varied, deterministic scores: softmax of sha256(image file name + class) values."""

    def classify(self, image_paths, candidates, templates=None):
        import hashlib
        import math

        from loupe.tools.conch_classifier import as_classes

        names = list(as_classes(candidates))
        out = []
        for p in image_paths:
            stem = Path(p).parent.name + "/" + Path(p).name
            logits = {n: int(hashlib.sha256(f"{stem}|{n}".encode()).hexdigest()[:6], 16) / 0xFFFFFF * 4 for n in names}
            z = sum(math.exp(v) for v in logits.values())
            probs = {n: math.exp(v) / z for n, v in logits.items()}
            out.append({"probs": probs, "logits": logits, "top": max(probs, key=probs.get), "cached": False})
        return out
