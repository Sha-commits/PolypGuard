from dataclasses import dataclass


@dataclass(frozen=True)
class PolypGuardConfig:
    num_classes: int = 2
    img_size: int = 512
    num_regions: int = 2
    region_size: int = 384

    global_hidden_dim: int = 256
    dropout: float = 0.3

    entropy_weight: float = 0.7
    uncertainty_weight: float = 0.3
    dynamic_threshold_scale: float = 1.25
    fallback_dynamic_threshold: float = 0.265

    batch_size: int = 16
    learning_rate: float = 1e-4
    epochs: int = 10
    seed: int = 42


CONFIG = PolypGuardConfig()
