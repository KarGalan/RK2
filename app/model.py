
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "outputs/stage2_dcgan_generator.pt")
)


class Generator(nn.Module):
    def __init__(self, z_dim: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(z_dim + 2, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_onehot = F.one_hot(y, 2).float()
        x = torch.cat([noise, y_onehot], dim=1)
        x = x.unsqueeze(-1).unsqueeze(-1)
        return self.layers(x)


class ModelService:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = None
        self.z_dim = 64

    @property
    def model_exists(self) -> bool:
        return self.model_path.exists()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.loaded:
            return

        if not self.model_exists:
            raise FileNotFoundError(
                f"Model file was not found: {self.model_path}"
            )

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
        )

        self.z_dim = int(checkpoint.get("z_dim", 64))
        model = Generator(z_dim=self.z_dim).to(self.device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        self.model = model

    @torch.inference_mode()
    def generate(
        self,
        age_group: str,
        seed: int,
        n_images: int = 1,
    ) -> list[Image.Image]:
        self.load()

        label = 0 if age_group == "<35" else 1

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        y = torch.full(
            (n_images,),
            label,
            dtype=torch.long,
            device=self.device,
        )
        z = torch.randn(
            n_images,
            self.z_dim,
            device=self.device,
        )

        output = self.model(z, y).detach().cpu()
        output = ((output + 1.0) / 2.0).clamp(0, 1)

        images = []
        for tensor in output:
            array = (
                tensor.permute(1, 2, 0).numpy() * 255
            ).round().astype(np.uint8)
            images.append(Image.fromarray(array, mode="RGB"))

        return images
