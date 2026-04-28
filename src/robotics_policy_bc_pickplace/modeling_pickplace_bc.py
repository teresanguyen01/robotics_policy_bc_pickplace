import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .configuration_pickplace_bc import PickPlaceBCConfig

# ImageNet normalization applied after [0,1] rescaling
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class PickPlaceBCModel(nn.Module):
    """Behavior cloning model: CNN (ResNet18) + MLP for pick-and-place.

    Input:
        image : (B, 3, H, W)  float32 in [0, 1]   — already CHW from LeRobot
        state : (B, 6)         float32 normalized   — joint degrees, z-scored

    Output:
        action : (B, 6)        float32 normalized   — predicted joint targets
    """

    def __init__(self, config: PickPlaceBCConfig):
        super().__init__()
        self.config = config

        # --- CNN backbone (ResNet18 without the final FC layer) ---
        weights = ResNet18_Weights.DEFAULT if config.use_pretrained_cnn else None
        backbone = resnet18(weights=weights)
        # Remove the classification head; keep avgpool → output (B, 512, 1, 1)
        self.cnn = nn.Sequential(*list(backbone.children())[:-1])

        if config.freeze_cnn:
            for p in self.cnn.parameters():
                p.requires_grad = False

        # ImageNet normalisation buffer (no grad, moves with .to(device))
        self.register_buffer(
            "img_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        )

        # --- MLP head ---
        mlp_input_dim = config.cnn_features_dim + config.state_dim
        layers = []
        prev_dim = mlp_input_dim
        for h in config.mlp_hidden_dims:
            layers += [nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(config.dropout)]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, config.action_dim))
        self.mlp = nn.Sequential(*layers)

        self._image_size = config.image_size

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # 1. Resize to 224×224 expected by ResNet18
        image = F.interpolate(image, size=self._image_size, mode="bilinear", align_corners=False)

        # 2. ImageNet normalisation (image is already in [0, 1])
        image = (image - self.img_mean) / self.img_std

        # 3. CNN: (B, 3, 224, 224) → (B, 512, 1, 1) → (B, 512)
        features = self.cnn(image).flatten(1)

        # 4. Concat features + normalised state → MLP → predicted action
        x = torch.cat([features, state], dim=1)
        return self.mlp(x)
