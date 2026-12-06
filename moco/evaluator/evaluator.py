import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from moco.dataset.Caltech256_dataset import Caltech256Dataset
from moco.model.vit_model import ViT
from moco.utils.misc import get_device, setup_logging


class Evaluator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dict_path = self.cfg.LOGGING.trained_model
        self.batch_size = self.cfg.EVALUATION.batch_size
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.build_dataloader()

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = ViT(self.cfg).to(self.device)
        state_dict = torch.load(self.state_dict_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def build_dataloader(self):
        if self.cfg.DATA.dataset == "caltech256":
            self.dataset = Caltech256Dataset(self.cfg, split="val", vis=True)
        else:
            raise ValueError(f"Could not recognize dataset {self.cfg.DATA.dataset}")

        self.loader = DataLoader(self.dataset, self.batch_size, shuffle=True)

    @torch.no_grad()
    def evaluate(self, seed=0):
        torch.manual_seed(seed)

        for batch_idx, (orig, x_q, x_k) in enumerate(self.loader):
            x_q, x_k = x_q.to(self.device), x_k.to(self.device)

            q, k = self.model(x_q), self.model(x_k)
            q, k = q[:, :1, :], k[:, :1, :]

            q = nn.functional.normalize(q, p=2, dim=-1)
            k = nn.functional.normalize(k, p=2, dim=-1)

            q, k = q.squeeze(dim=1), k.squeeze(dim=1)

            similarity = q @ k.T

            print(similarity)
