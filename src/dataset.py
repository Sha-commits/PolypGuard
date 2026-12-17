import os

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class PolypDataset(Dataset):
    CLASS_NAMES = ('non-polyp', 'polyp')
    FOLDER_ALIASES = {
        'non-polyp': ('non-polyp', 'nonpolyp', 'non_polyp', 'normal'),
        'polyp': ('polyp', 'polyps', 'polyp-positive'),
    }

    def __init__(self, root_dir, img_size=512, phase='train'):
        self.root_dir = root_dir
        self.img_size = int(img_size)
        self.phase = phase.lower()
        self.images = []
        self.labels = []

        for label, class_name in enumerate(self.CLASS_NAMES):
            folder = None
            for alias in self.FOLDER_ALIASES[class_name]:
                candidate = os.path.join(root_dir, alias)
                if os.path.isdir(candidate):
                    folder = candidate
                    break
            if folder is None:
                continue
            for filename in sorted(os.listdir(folder)):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(folder, filename))
                    self.labels.append(label)

        if self.phase == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomVerticalFlip(0.3),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        try:
            with Image.open(path) as opened:
                image = opened.convert('RGB')
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Unable to read image {path}: {exc}') from exc
        return {'image': self.transform(image), 'label': torch.tensor(self.labels[idx], dtype=torch.long)}

    def get_input_image(self, idx):
        with Image.open(self.images[idx]) as opened:
            return opened.convert('RGB')


def create_stratified_dataloaders(root, batch_size=16, img_size=512, seed=42):
    root = os.fspath(root)
    if any(os.path.isdir(os.path.join(root, split)) for split in ('train', 'val', 'test')):
        raise ValueError(
            f'Expected class folders directly under {root}; '
            'this loader creates the train/validation/test split itself.'
        )

    full_dataset = PolypDataset(root, img_size=img_size, phase='train')
    class_counts = torch.bincount(torch.tensor(full_dataset.labels), minlength=2)
    if torch.any(class_counts == 0):
        raise ValueError(
            'Both polyp and non-polyp folders must contain images; '
            f'found non-polyp={class_counts[0].item()}, polyp={class_counts[1].item()}'
        )

    indices = np.arange(len(full_dataset))
    labels = np.asarray(full_dataset.labels)
    train_indices, remainder_indices = train_test_split(
        indices,
        train_size=0.70,
        random_state=seed,
        stratify=labels,
    )
    val_indices, test_indices = train_test_split(
        remainder_indices,
        train_size=0.50,
        random_state=seed,
        stratify=labels[remainder_indices],
    )

    train_dataset = Subset(
        PolypDataset(root, img_size=img_size, phase='train'),
        train_indices.tolist(),
    )
    val_dataset = Subset(
        PolypDataset(root, img_size=img_size, phase='val'),
        val_indices.tolist(),
    )
    test_dataset = Subset(
        PolypDataset(root, img_size=img_size, phase='test'),
        test_indices.tolist(),
    )

    workers = 0
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
