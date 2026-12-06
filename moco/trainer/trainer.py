import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from moco.dataset.Caltech256_dataset import Caltech256Dataset
from moco.model.vit_model import ViT
from moco.utils.misc import get_device, log_epoch, setup_logging


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_epochs = self.cfg.TRAINING.n_epochs
        self.batch_size = self.cfg.TRAINING.batch_size
        self.lr = float(self.cfg.TRAINING.lr)
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.optimizer = torch.optim.AdamW(self.query_enc.parameters(), lr=self.lr)
        self.loss_fn = nn.CrossEntropyLoss()
        self.build_dataloaders()

        self.training_steps = 1
        self.validation_steps = 1

        self.queue = torch.randn(
            self.batch_size * self.cfg.TRAINING.queue_batches, 1, self.cfg.MODEL.embed_dim, device=self.device
        )
        self.queue = nn.functional.normalize(self.queue, p=2, dim=-1)

        self.temperature = float(self.cfg.TRAINING.temperature)
        self.momentum = float(self.cfg.TRAINING.momentum)

    def build_dataloaders(self):
        if self.cfg.DATA.dataset == "caltech256":
            self.train_dataset = Caltech256Dataset(self.cfg, split="train")
            self.val_dataset = Caltech256Dataset(self.cfg, split="val")
        else:
            raise ValueError(f"Could not recognize dataset {self.cfg.DATA.dataset}")

        self.train_loader = DataLoader(
            self.train_dataset, self.batch_size, shuffle=True, num_workers=8, persistent_workers=True
        )
        self.val_loader = DataLoader(
            self.val_dataset, self.batch_size, shuffle=False, num_workers=8, persistent_workers=True
        )

    def build_model(self):
        self.device = get_device(self.logger)
        self.query_enc = ViT(self.cfg).to(self.device)
        self.key_enc = copy.deepcopy(self.query_enc)

        for param in self.key_enc.parameters():
            param.requires_grad = False

    def train(self):
        for epoch in range(self.n_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate_one_epoch(epoch)

            log_epoch(
                self.logger,
                self.writer,
                epoch,
                self.n_epochs,
                train_loss,
                val_loss,
                self.experiment_dir,
                self.query_enc,
            )

    def train_one_epoch(self, epoch):
        pbar = tqdm(self.train_loader, desc=f"Training epoch {epoch+1}")
        total_loss = 0.0

        for x_q, x_k in pbar:
            self.optimizer.zero_grad()

            x_q, x_k = x_q.to(self.device), x_k.to(self.device)

            B = x_q.shape[0]

            q = self.query_enc(x_q)

            with torch.no_grad():
                k = self.key_enc(x_k)

            q = q[:, :1, :]
            k = k[:, :1, :]

            q = nn.functional.normalize(q, p=2, dim=-1)
            k = nn.functional.normalize(k, p=2, dim=-1)

            pos_logits = torch.bmm(q, k.transpose(-2, -1)).squeeze(-1)
            neg_logits = torch.mm(q.squeeze(dim=1), self.queue.squeeze(dim=1).transpose(-2, -1))
            logits = torch.cat([pos_logits, neg_logits], dim=1)

            labels = torch.zeros(B, device=self.device, dtype=torch.long)

            loss = self.loss_fn((logits / self.temperature), labels)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

            with torch.no_grad():
                for param_q, param_k in zip(self.query_enc.parameters(), self.key_enc.parameters()):
                    param_k.mul_(self.momentum).add_(param_q, alpha=1 - self.momentum)

            self.queue = torch.cat([self.queue[B:, :, :], k], dim=0)

            self.writer.add_scalar("Training-Step-Loss", loss.item(), self.training_steps)
            self.training_steps += 1

        return total_loss / len(self.train_loader)

    def validate_one_epoch(self, epoch):
        pbar = tqdm(self.val_loader, desc=f"Validating epoch {epoch+1}")
        total_loss = 0.0

        with torch.no_grad():
            for x_q, x_k in pbar:
                x_q, x_k = x_q.to(self.device), x_k.to(self.device)

                B = x_q.shape[0]

                q = self.query_enc(x_q)
                k = self.key_enc(x_k)

                q = q[:, :1, :]
                k = k[:, :1, :]

                q = nn.functional.normalize(q, p=2, dim=-1)
                k = nn.functional.normalize(k, p=2, dim=-1)

                pos_logits = torch.bmm(q, k.transpose(-2, -1)).squeeze(-1)
                neg_logits = torch.mm(q.squeeze(dim=1), self.queue.squeeze(dim=1).transpose(-2, -1))
                logits = torch.cat([pos_logits, neg_logits], dim=1)

                labels = torch.zeros(B, device=self.device, dtype=torch.long)
                loss = self.loss_fn((logits / self.temperature), labels)
                total_loss += loss.item()

                self.writer.add_scalar("Validation-Step-Loss", loss.item(), self.validation_steps)
                self.validation_steps += 1

        return total_loss / len(self.val_loader)
