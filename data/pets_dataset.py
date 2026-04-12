from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import xml.etree.ElementTree as ET
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_augmentations(mode="train", image_size=224):
    pipeline = [A.Resize(image_size, image_size)]

    if mode == "train":
        pipeline += [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
        ]

    pipeline += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]

    return A.Compose(
        pipeline,
        bbox_params=A.BboxParams(
            format="coco",
            label_fields=["labels"]
        )
    )


class  PetsDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=224):
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "images"
        self.annotation_dir = self.root_dir / "annotations"
        self.xml_dir = self.annotation_dir / "xmls"
        self.mask_dir = self.annotation_dir / "trimaps"
        self.image_size = image_size
        self.transforms = build_augmentations(split, image_size)

        list_path = self.annotation_dir / "list.txt"
        self.records = []

        with open(list_path, "r") as file:
            for line in file:
                if line.startswith("#"):
                    continue
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                self.records.append((parts[0], int(parts[1]) - 1))

        rng = np.random.default_rng(42)
        shuffled = rng.permutation(len(self.records))
        total = len(shuffled)

        if split == "train":
            self.indices = shuffled[: int(0.8 * total)]
        elif split == "val":
            self.indices = shuffled[int(0.8 * total): int(0.9 * total)]
        else:
            self.indices = shuffled[int(0.9 * total):]

    def __len__(self):
        return len(self.indices)

    def _read_bbox(self, xml_file, width, height):
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            box = root.find("object").find("bndbox")

            x1 = float(box.find("xmin").text)
            y1 = float(box.find("ymin").text)
            x2 = float(box.find("xmax").text)
            y2 = float(box.find("ymax").text)

            w = x2 - x1
            h = y2 - y1
            return [x1, y1, w, h]
        except:
            return [0, 0, width, height]

    def __getitem__(self, idx):
        sample_idx = self.indices[idx]
        image_id, label = self.records[sample_idx]

        image_path = self.images_dir / f"{image_id}.jpg"
        image = np.array(Image.open(image_path).convert("RGB"))
        h, w = image.shape[:2]

        xml_path = self.xml_dir / f"{image_id}.xml"
        bbox = self._read_bbox(xml_path, w, h)

        transformed = self.transforms(
            image=image,
            bboxes=[bbox],
            labels=[label]
        )

        image_tensor = transformed["image"]

        bx, by, bw, bh = transformed["bboxes"][0]
        bbox_tensor = torch.tensor(
            [bx + bw / 2, by + bh / 2, bw, bh],
            dtype=torch.float32
        )

        mask_path = self.mask_dir / f"{image_id}.png"
        if mask_path.exists():
            mask = np.array(Image.open(mask_path).convert("L"))
            mask = np.clip(mask - 1, 0, 2).astype(np.uint8)
            mask = np.array(
                Image.fromarray(mask).resize(
                    (self.image_size, self.image_size),
                    Image.NEAREST
                )
            )
            mask_tensor = torch.from_numpy(mask).long()
        else:
            mask_tensor = torch.zeros(
                (self.image_size, self.image_size),
                dtype=torch.long
            )

        return {
            "image": image_tensor,
            "label": torch.tensor(label),
            "bbox": bbox_tensor,
            "mask": mask_tensor,
        }
