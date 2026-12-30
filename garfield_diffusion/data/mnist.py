"""MNIST, used to validate the DDPM implementation."""

from pathlib import Path

from torch.utils.data import Dataset
from torchvision import datasets, transforms


class MnistDataset(Dataset):
    def __init__(self, split: str = 'train', size: int = 28, channels: int = 1):
        t = [transforms.Resize((size, size)), transforms.ToTensor()]
        if channels == 3:
            t.insert(1, transforms.Grayscale(num_output_channels=3))
        t.append(transforms.Normalize((0.5,) * channels, (0.5,) * channels))
        self.transform = transforms.Compose(t)

        data_root = Path(__file__).resolve().parents[2] / "data"
        self.dataset = datasets.MNIST(
            root=data_root,
            train=(split == 'train'),
            download=True,
            transform=self.transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, _ = self.dataset[idx]
        return image
