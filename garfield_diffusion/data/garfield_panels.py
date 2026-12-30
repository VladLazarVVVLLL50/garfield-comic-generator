"""Datasets of Garfield images for the models trained from scratch."""

from pathlib import Path
import csv
from typing import List, Dict

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _to_rgb(img: Image.Image) -> Image.Image:
    return img.convert("RGB")


def _open_image(path: Path) -> Image.Image:
    """Open an image as RGB; for animated GIF files the first frame is used."""
    img = Image.open(path)
    if getattr(img, "is_animated", False):
        img.seek(0)
    return img.convert("RGB")


def _resolve_path(local_path: str, image_root: Path) -> Path:
    """Resolve a manifest path against `image_root`.

    Everything up to and including a `garfield_archive` folder is dropped.
    """
    path = Path(local_path)
    if not path.is_absolute():
        parts = path.parts
        if "garfield_archive" in parts:
            idx = parts.index("garfield_archive")
            path = image_root / Path(*parts[idx + 1:])
        else:
            path = image_root / path
    return path


class GarfieldPanels(Dataset):
    """Images listed in a manifest CSV with a `local_path` (and optionally `img_path`) column."""

    def __init__(
        self,
        manifest_path: str,
        image_root: str,
        size: int = 256,
    ):
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root)

        with open(self.manifest_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.rows: List[Dict[str, str]] = [row for row in reader if row.get("local_path")]

        self.transform = transforms.Compose([
            transforms.Lambda(_to_rgb),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        local_path = row.get("img_path") or row.get("local_path")
        if not local_path:
            raise RuntimeError(f"Missing image path in manifest row {idx}")

        path = _resolve_path(local_path, self.image_root)

        # Scraped files can be truncated; skip them instead of stopping the training.
        try:
            img = _open_image(path)
            return self.transform(img)
        except Exception as e:
            print(f"Warning: skipping corrupt image at {path}: {e}")
            return self.__getitem__((idx + 1) % len(self))


class GarfieldPanelsDir(Dataset):
    """All images found in a folder and its subfolders."""

    def __init__(
        self,
        root_dir: str,
        size: int = 256,
    ):
        self.root_dir = Path(root_dir)
        exts = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
        self.files = sorted([
            p for p in self.root_dir.glob("**/*")
            if p.suffix.lower() in exts
        ])
        if not self.files:
            raise RuntimeError(f"No images found under {self.root_dir}")

        self.transform = transforms.Compose([
            transforms.Lambda(_to_rgb),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.files[idx]

        try:
            img = _open_image(path)
            return self.transform(img)
        except Exception as e:
            print(f"Warning: skipping corrupt image at {path}: {e}")
            return self.__getitem__((idx + 1) % len(self))
