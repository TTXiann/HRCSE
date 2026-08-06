import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as v2F

# Binary label mapping: 0 (background) -> 0, non-zero (change) -> 1
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def binary_rgb_to_class(x: torch.Tensor) -> torch.Tensor:
    # x: [1,H,W], uint8
    c = x[0]

    # 0 -> 0, non-zero (non-black) -> 1
    y = (c != 0).to(torch.long)

    return y


class JointTransformTrain:
    """Training augmentation: random crop / horizontal flip / vertical flip / 90-degree rotation / temporal swap, applied jointly to images and label."""

    def __init__(self, resize):
        self.resize = resize

        self.to_tensor = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        self.label_transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=False),
            v2.Lambda(binary_rgb_to_class),
        ])
        self.normalize = v2.Normalize(mean=MEAN, std=STD)

    def __call__(self, image1, image2, label):
        image1 = self.to_tensor(image1)
        image2 = self.to_tensor(image2)
        label = self.label_transform(label).unsqueeze(0)  # [1,H,W]

        # === Random Resized Crop ===
        if torch.rand(()) < 0.5:
            h, w = label.shape[-2:]
            scale = torch.empty(1).uniform_(0.8, 1.0).item()
            new_h = max(1, int(h * scale))
            new_w = max(1, int(w * scale))

            if new_h < h or new_w < w:
                top  = torch.randint(0, h - new_h + 1, (1,)).item()
                left = torch.randint(0, w - new_w + 1, (1,)).item()

                image1 = v2F.crop(image1, top, left, new_h, new_w)
                image2 = v2F.crop(image2, top, left, new_h, new_w)
                label  = v2F.crop(label,  top, left, new_h, new_w)

                image1 = v2F.resize(image1, (h, w),
                                    interpolation=v2.InterpolationMode.BICUBIC,
                                    antialias=True)
                image2 = v2F.resize(image2, (h, w),
                                    interpolation=v2.InterpolationMode.BICUBIC,
                                    antialias=True)
                label  = v2F.resize(label, (h, w),
                                    interpolation=v2.InterpolationMode.NEAREST)

        # === Random Horizontal Flip ===
        if torch.rand(()) < 0.5:
            image1 = v2F.horizontal_flip(image1)
            image2 = v2F.horizontal_flip(image2)
            label  = v2F.horizontal_flip(label)

        # === Random Vertical Flip ===
        if torch.rand(()) < 0.5:
            image1 = v2F.vertical_flip(image1)
            image2 = v2F.vertical_flip(image2)
            label  = v2F.vertical_flip(label)

        # === Random Rotation ===
        if torch.rand(()) < 0.5:
            k = int(torch.randint(1, 4, (1,)).item())
            image1 = torch.rot90(image1, k, dims=(-2, -1))
            image2 = torch.rot90(image2, k, dims=(-2, -1))
            label  = torch.rot90(label,  k, dims=(-2, -1))

        # === Random Swap ===
        if torch.rand(()) < 0.5:  # temporal swap does not change change semantics in the binary setting
            image1, image2 = image2, image1

        image1 = self.normalize(image1)
        image2 = self.normalize(image2)
        return image1, image2, label


class JointTransformEval:
    """Eval transform: normalization + label mapping only."""

    def __init__(self, resize):
        self.resize = resize

        self.image_transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=MEAN, std=STD),
        ])
        self.label_transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.uint8, scale=False),
            v2.Lambda(binary_rgb_to_class),
        ])

    def __call__(self, image1, image2, label):
        image1 = self.image_transform(image1)
        image2 = self.image_transform(image2)
        label = self.label_transform(label)
        return image1, image2, label
