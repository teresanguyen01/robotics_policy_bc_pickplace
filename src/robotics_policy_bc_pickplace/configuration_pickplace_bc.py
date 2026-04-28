from dataclasses import dataclass, field


@dataclass
class PickPlaceBCConfig:
    """Configuration for the pick-and-place behavior cloning model.

    Architecture: ResNet18 CNN → feature vector (512) → concat with state (6)
                  → MLP [512+6 → 512 → 256] → action (6)
    """

    # Input dimensions (from dataset inspection)
    state_dim: int = 6
    action_dim: int = 6

    # Image preprocessing: resize to this before ResNet18
    image_size: tuple = (224, 224)

    # ResNet18 outputs 512-dim feature vector (after global avg pool)
    cnn_features_dim: int = 512

    # MLP hidden layer sizes (after CNN features + state concatenation)
    mlp_hidden_dims: list = field(default_factory=lambda: [512, 256])

    dropout: float = 0.1

    # ImageNet pretrained weights for CNN
    use_pretrained_cnn: bool = True

    # Set True to freeze CNN backbone (faster training, less GPU memory)
    freeze_cnn: bool = False

    # Normalization statistics — populated by the trainer from the dataset
    state_mean: list = field(default_factory=list)
    state_std: list = field(default_factory=list)
    action_mean: list = field(default_factory=list)
    action_std: list = field(default_factory=list)
