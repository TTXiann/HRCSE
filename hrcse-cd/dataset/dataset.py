import os
from os.path import join as osp
from PIL import Image
import torch
from torch.utils.data import Dataset as TorchDataset


file_root = '/project/datasets'


def txt_to_list(file_path, strip_lines=True, skip_empty=True):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if strip_lines:
            lines = [line.strip() for line in lines]
        if skip_empty:
            lines = [line for line in lines if line]

        return sorted(lines)
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: file '{file_path}' not found")
    except Exception as e:
        raise Exception(f"Error: failed to read file: {e}")


def get_image_paths(dataset_folder, mode):
    """
    dataset_folder: /project/datasets/RSICD/LEVIR-CD256
      - A/
      - B/
      - label/
      - list/train.txt, val.txt, test.txt
    """
    image_names = txt_to_list(os.path.join(dataset_folder, 'list', f'{mode}.txt'))
    before_image_paths, after_image_paths, label_paths = [], [], []
    for name in image_names:
        before_image_paths.append(os.path.join(dataset_folder, 'A', name))
        after_image_paths.append(os.path.join(dataset_folder, 'B', name))
        label_paths.append(os.path.join(dataset_folder, 'label', name))

    assert len(before_image_paths) == len(after_image_paths) == len(label_paths), \
        "A/B/label count mismatch, please check the list and folder contents"

    return before_image_paths, after_image_paths, label_paths


class Dataset(TorchDataset):
    def __init__(self, dataset, mode, transform=None, root=file_root):
        self.root = root
        self.dataset = dataset
        self.mode = mode

        dataset_folder = osp(root, 'RSICD', dataset)  # /project/datasets/RSICD/LEVIR-CD256

        (self.before_image_paths, self.after_image_paths, self.label_paths) = get_image_paths(dataset_folder, mode)

        self.transform = transform

        print(f"[{dataset}][{mode}] {len(self.before_image_paths)} samples")

    def __len__(self):
        return len(self.before_image_paths)

    def __getitem__(self, idx):
        before_image_name = self.before_image_paths[idx]
        after_image_name = self.after_image_paths[idx]
        label_name = self.label_paths[idx]

        image1 = Image.open(before_image_name).convert('RGB')
        image2 = Image.open(after_image_name).convert('RGB')
        label  = Image.open(label_name).convert('L')   # adjust as needed

        if self.transform is not None:
            image1, image2, label = self.transform(image1, image2, label)

        return image1, image2, label, label_name

    def get_img_info(self, idx):
        with Image.open(self.before_image_paths[idx]) as img:
            w, h = img.size
        return {"height": h, "width": w, "name": self.before_image_paths[idx]}
