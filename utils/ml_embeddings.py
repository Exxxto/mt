"""Optional, cached visual features for offline bench-slot experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np


MODEL_REPO = "facebookresearch/dinov2"
MODEL_NAME = "dinov2_vits14"
FEATURE_CACHE_VERSION = 1


def cosine_margin_match(scores: dict[str, float], min_score: float,
                        min_margin: float) -> tuple[str | None, float, float]:
    """Return a class only when both its score and lead over another class are clear."""
    ranked = sorted(((name, float(score)) for name, score in scores.items()
                     if np.isfinite(score)), key=lambda item: (-item[1], item[0]))
    if not ranked:
        return None, float("nan"), float("nan")
    best_name, best_score = ranked[0]
    margin = best_score - ranked[1][1] if len(ranked) > 1 else 0.0
    if len(ranked) < 2 or best_score < min_score or margin < min_margin:
        return None, best_score, margin
    return best_name, best_score, margin


def _load_dinov2(cache_dir: Path):
    import torch

    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache_dir).free < 512 * 1024 * 1024:
        raise RuntimeError(f"Less than 512 MiB free for DINOv2 cache: {cache_dir}")
    torch.hub.set_dir(str(cache_dir / "torch_hub"))
    model = torch.hub.load(MODEL_REPO, MODEL_NAME, trust_repo=True, skip_validation=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    return torch, model, device


def _feature_key(image: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(image))).hexdigest()


def extract_embeddings(images: list[np.ndarray], cache_dir: Path,
                       batch_size: int = 32, use_cache: bool = True) -> np.ndarray:
    """Extract normalized DINOv2 ViT-S/14 CLS features, reusing a disk cache."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not images:
        return np.empty((0, 384), dtype=np.float32)
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "dinov2_vits14_features.npz"
    cached = {}
    if use_cache and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as archive:
            if int(archive["version"]) == FEATURE_CACHE_VERSION:
                cached = {key: value for key, value in zip(archive["keys"].tolist(),
                                                           archive["vectors"])}
    keys = [_feature_key(image) for image in images]
    missing = list(dict.fromkeys(key for key in keys if key not in cached))
    if missing:
        image_by_key = {key: image for key, image in zip(keys, images)}
        torch, model, device = _load_dinov2(cache_dir)
        from PIL import Image, ImageOps
        from torchvision.transforms import functional as vision

        tensors = []
        for key in missing:
            rgb = cv2.cvtColor(image_by_key[key], cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            pil = ImageOps.pad(pil, (224, 224), method=Image.Resampling.BICUBIC)
            tensor = vision.to_tensor(pil)
            tensors.append(vision.normalize(tensor, mean=(0.485, 0.456, 0.406),
                                            std=(0.229, 0.224, 0.225)))
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start:start + batch_size]).to(device)
                features = model.forward_features(batch)["x_norm_clstoken"]
                features = torch.nn.functional.normalize(features.float(), dim=1)
                vectors.extend(features.cpu().numpy())
        cached.update(zip(missing, vectors))
        if use_cache:
            temp_path = cache_path.with_suffix(".npz.tmp")
            with temp_path.open("wb") as stream:
                np.savez_compressed(stream, version=np.array(FEATURE_CACHE_VERSION),
                                    keys=np.asarray(list(cached), dtype="U64"),
                                    vectors=np.asarray(list(cached.values()), dtype=np.float32))
            temp_path.replace(cache_path)
            (cache_dir / "dinov2_vits14_features.json").write_text(
                json.dumps({"model": MODEL_NAME, "repo": MODEL_REPO,
                            "features": len(cached), "dimensions": 384,
                            "cache_version": FEATURE_CACHE_VERSION}, indent=2), encoding="utf-8")
    return np.asarray([cached[key] for key in keys], dtype=np.float32)


def load_template_references(template_dirs: list[Path], cache_dir: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Read existing bench/field template PNGs and return vectors plus source metadata."""
    paths = sorted(path for directory in template_dirs
                   for path in Path(directory).glob("*.png"))
    images = [cv2.imread(str(path)) for path in paths]
    valid = [(path, image) for path, image in zip(paths, images) if image is not None]
    if not valid:
        raise RuntimeError("No readable template PNGs found")
    vectors = extract_embeddings([image for _, image in valid], cache_dir)
    names = [path.stem.split("__", 1)[0] for path, _ in valid]
    return vectors, names, [str(path) for path, _ in valid]


def benchmark_inference(image: np.ndarray, cache_dir: Path, repeats: int = 12) -> dict:
    """Measure warm single-crop encoder latency after model loading and two warmups."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    import time
    torch, model, device = _load_dinov2(cache_dir)
    from PIL import Image, ImageOps
    from torchvision.transforms import functional as vision

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = ImageOps.pad(Image.fromarray(rgb), (224, 224), method=Image.Resampling.BICUBIC)
    tensor = vision.normalize(vision.to_tensor(pil), mean=(0.485, 0.456, 0.406),
                              std=(0.229, 0.224, 0.225)).unsqueeze(0).to(device)
    with torch.inference_mode():
        for _ in range(2):
            model.forward_features(tensor)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(repeats):
            model.forward_features(tensor)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {"repeats": repeats, "mean_ms": elapsed * 1000 / repeats,
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available() else 0,
            "device": str(device)}


def prototype_scores(embeddings: np.ndarray, references: np.ndarray,
                     reference_classes: list[str]) -> list[dict[str, float]]:
    """Score each class by its closest template, retaining all classes for margin checks."""
    if embeddings.ndim != 2 or references.ndim != 2 or embeddings.shape[1] != references.shape[1]:
        raise ValueError("embedding dimensions must match")
    if len(references) != len(reference_classes):
        raise ValueError("every reference vector needs a class")
    similarities = embeddings @ references.T
    class_indices: dict[str, list[int]] = {}
    for index, name in enumerate(reference_classes):
        class_indices.setdefault(name, []).append(index)
    return [{name: float(np.max(row[indices])) for name, indices in class_indices.items()}
            for row in similarities]
