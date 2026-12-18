from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from src.losses import HybridSegmentationLoss
from src.model import build_attention_unet


class ProcessedBraTSDataset(Dataset):
    def __init__(self, processed_dir: str):
        self.root = Path(processed_dir)
        self.image_paths = sorted(self.root.glob("*_processed.npy"))
        if not self.image_paths:
            raise FileNotFoundError(f"No processed arrays found in {processed_dir}")

        self.mask_paths = [path.with_name(path.name.replace("_processed.npy", "_mask.npy")) for path in self.image_paths]
        missing = [path for path in self.mask_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing masks for {len(missing)} processed arrays")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = np.load(self.image_paths[index]).astype(np.float32)
        mask = np.load(self.mask_paths[index]).astype(np.float32)
        return torch.from_numpy(image), torch.from_numpy(mask[None, ...])


def train(epochs: int = 100, batch_size: int = 8, learning_rate: float = 1e-4) -> Path:
    random.seed(42)
    torch.manual_seed(42)

    dataset = ProcessedBraTSDataset("data/processed")
    validation_size = max(1, int(len(dataset) * 0.2))
    training_size = len(dataset) - validation_size
    train_set, validation_set = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_set, batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_attention_unet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    positive_pixels = sum(float(np.load(path).sum()) for path in dataset.mask_paths)
    total_pixels = len(dataset) * 240 * 240
    positive_weight = (total_pixels - positive_pixels) / max(positive_pixels, 1.0)
    loss_function = HybridSegmentationLoss(pos_weight=positive_weight).to(device)
    print(f"Using positive-class weight: {positive_weight:.2f}")

    for epoch in range(epochs):
        model.train()
        training_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(images), masks)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * images.size(0)

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for images, masks in validation_loader:
                images, masks = images.to(device), masks.to(device)
                validation_loss += loss_function(model(images), masks).item() * images.size(0)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"train_loss={training_loss / training_size:.4f} "
            f"val_loss={validation_loss / validation_size:.4f}"
        )

    checkpoint_path = Path("checkpoints") / "attention_unet.pt"
    checkpoint_path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    return checkpoint_path


if __name__ == "__main__":
    checkpoint = train()
    print(f"Saved checkpoint to {checkpoint}")
