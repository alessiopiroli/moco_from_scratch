from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class Caltech256Dataset(Dataset):
    def __init__(self, cfg, split="train", vis=False):
        self.cfg = cfg
        self.vis = vis
        self.split = split
        self.root_dir = Path(self.cfg.DATA.root_dir)
        self.classes_dir = Path.joinpath(self.root_dir, Path("caltech256", Path("256_ObjectCategories")))
        self.img_size = self.cfg.DATA.img_size
        self.min_resize_scale = float(self.cfg.DATA.min_resize_scale)
        self.max_resize_scale = float(self.cfg.DATA.max_resize_scale)
        self.grayscale_prob = float(self.cfg.DATA.grayscale_prob)

        self.folders = sorted([p for p in self.classes_dir.iterdir() if p.is_dir()])
        self.dict = {}

        for folder in self.folders:
            images_paths = sorted(folder.rglob("*.jpg"))
            self.dict[folder.name] = images_paths

        self.split_paths = []
        self.split_ratio = float(self.cfg.DATA.split_ratio)

        for category, paths in self.dict.items():
            n = int(self.split_ratio * len(paths))
            if self.split == "train":
                self.split_paths.append(paths[:n])
            else:
                self.split_paths.append(paths[n:])

        self.split_paths = [path for pathlist in self.split_paths for path in pathlist]

        self.img_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.RandomResizedCrop(self.img_size, scale=(self.min_resize_scale, self.max_resize_scale)),
                transforms.ColorJitter(
                    brightness=float(self.cfg.DATA.brightness),
                    contrast=float(self.cfg.DATA.contrast),
                    saturation=float(self.cfg.DATA.saturation),
                ),
                transforms.RandomGrayscale(float(self.cfg.DATA.grayscale_prob)),
                transforms.RandomHorizontalFlip(float(self.cfg.DATA.horizontal_flip_prob)),
            ]
        )

        self.base_transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Resize((self.img_size, self.img_size))]
        )

    def __len__(self):
        return len(self.split_paths)

    def __getitem__(self, idx):
        image_path = self.split_paths[idx]
        if not image_path.exists():
            raise FileNotFoundError(f"Could not open image")

        image = Image.open(image_path).convert("RGB")

        aug1 = self.img_transform(image)
        aug2 = self.img_transform(image)

        if self.vis:
            image = self.base_transform(image)
            return image, aug1, aug2

        return aug1, aug2
