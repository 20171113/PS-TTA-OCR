import os

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class GaussianNoise_:
    def __init__(self, sigma=1.0):
        self.sigma = sigma

    def __call__(self, img):
        img_array = np.array(img)
        img_final = img_array + np.random.normal(
            loc=0, scale=self.sigma, size=img_array.shape
        )
        img_final = np.clip(img_final.astype(np.uint8), a_min=0, a_max=255)
        img_final = Image.fromarray(img_final.astype(np.uint8))
        return img_final


# Motion blur adapted from https://github.com/mohammadnabia/Motion-Blur-Spatial-Frequency-Domain
class MotionBlur_:
    def __init__(self, size=10, angle=0):
        self.size = size
        self.angle = angle

    def __call__(self, img):
        img_ = np.array(img)
        img_ = self.motion_blur(img_, self.size, self.angle)
        img_final = Image.fromarray(img_)

        return img_final

    def motion_blur(self, img, size=None, angle=None):
        k = np.zeros((size, size), dtype=np.float32)
        k[(size - 1) // 2, :] = np.ones(size, dtype=np.float32)
        k = cv2.warpAffine(
            k,
            cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0),
            (size, size),
        )
        k = k * (1.0 / np.sum(k))
        return cv2.filter2D(img, -1, k)


class CustomPixelShuffle:
    def __call__(self, tensor):
        C, H, W = tensor.shape
        flat_tensor = tensor.view(C, -1)
        perm_idx = torch.randperm(H * W)
        shuffled_tensor = flat_tensor[:, perm_idx]
        return shuffled_tensor.view(C, H, W)


class DigitData(Dataset):
    def __init__(self, path, path2, transform=None):
        self.path = path
        self.size = (64, 64)

        self.image_files = pd.read_csv(os.path.join(path, path2))

        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose(
                [transforms.Resize(self.size), transforms.ToTensor()]
            )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        path = os.path.join(self.path, self.image_files.iloc[idx, 0])
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        target = int(self.image_files.iloc[idx, 1])
        return img, target


def make_dataloader(path, path2, batch_size=100, transform=None):
    dataset = DigitData(path, path2, transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def get_transforms(data_loader):
    mean = 0.0
    std = 0.0
    nb_samples = 0

    for data, _ in data_loader:
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)

        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples

    custom_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean.tolist(), std.tolist()),
        ]
    )

    return custom_transform


class DigitData_TTAug_v2(DigitData):
    def __init__(self, path, path2, transform_list):
        super().__init__(
            path, path2, transform=lambda image: [fn(image) for fn in transform_list]
        )


def make_views(transform):
    """Original view, three positive views, then the pixel-shuffled negative view."""
    mean_ = transform.transforms[-1].mean
    std_ = transform.transforms[-1].std
    return [
        transforms.Compose(
            [
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean_, std=std_),
            ]
        ),
        transforms.Compose(
            [
                GaussianNoise_(2),
                transforms.Resize((64, 64)),
                transforms.RandomAffine(degrees=15, shear=(27, 33)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean_, std=std_),
            ]
        ),
        transforms.Compose(
            [
                GaussianNoise_(2),
                transforms.Resize((64, 64)),
                transforms.RandomAffine(degrees=0, shear=(-30, 30)),
                MotionBlur_(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean_, std=std_),
            ]
        ),
        transforms.Compose(
            [
                GaussianNoise_(2),
                transforms.Resize((64, 64)),
                transforms.RandomAffine(degrees=0, shear=(-30, 30)),
                transforms.ColorJitter(brightness=0.5, contrast=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean_, std=std_),
            ]
        ),
        transforms.Compose(
            [
                GaussianNoise_(2),
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
                CustomPixelShuffle(),
                transforms.Normalize(mean=mean_, std=std_),
            ]
        ),
    ]
