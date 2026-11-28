# Teammate C runner: Random-Init Baseline + ImageNet-Pretrained ResNet-18 Ceiling.

from src.config import MAX_TRIALS_PER_MODEL
from src.models.classifiers import EncoderClassifier, ResNet18Classifier
from src.trainers.train_image_clf import run_image_classifier_suite

# Random-Init Baseline (same encoder + head architecture as Fine-Tune, random weights).
BASELINE_TRIALS = [
    {"trial_id": "base_t01", "lr": 3e-3, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "base_t02", "lr": 1e-3, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "base_t03", "lr": 1e-3, "backbone_lr_scale": 1.0, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "base_t04", "lr": 5e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "base_t05", "lr": 5e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "base_t06", "lr": 3e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "base_t07", "lr": 1e-3, "backbone_lr_scale": 1.0, "weight_decay": 1e-3, "dropout": 0.4, "batch_size": 64},
    {"trial_id": "base_t08", "lr": 3e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.1, "batch_size": 64},
]

# ResNet-18 Ceiling: 8 trials total testing BOTH stems (4 standard + 4 small_64).
RESNET18_TRIALS = [
    {"trial_id": "rn_t01", "stem_mode": "standard", "lr": 1e-3, "backbone_lr_scale": 0.1, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "rn_t02", "stem_mode": "standard", "lr": 5e-4, "backbone_lr_scale": 0.2, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "rn_t03", "stem_mode": "standard", "lr": 3e-4, "backbone_lr_scale": 0.3, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "rn_t04", "stem_mode": "standard", "lr": 1e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 64},
    {"trial_id": "rn_t05", "stem_mode": "small_64", "lr": 1e-3, "backbone_lr_scale": 0.2, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "rn_t06", "stem_mode": "small_64", "lr": 5e-4, "backbone_lr_scale": 0.3, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "rn_t07", "stem_mode": "small_64", "lr": 3e-4, "backbone_lr_scale": 0.5, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "rn_t08", "stem_mode": "small_64", "lr": 3e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 64},
]

assert len(BASELINE_TRIALS) <= MAX_TRIALS_PER_MODEL
assert len(RESNET18_TRIALS) <= MAX_TRIALS_PER_MODEL


def run_baseline_suite(npz_data, latent_dim, results_root, num_workers=2):
    """Run Random-Init Baseline (<=8 trials on 100%, then 3 seeds on 10%)."""
    def _build_model(cfg):
        return EncoderClassifier(
            latent_dim=int(latent_dim),
            dropout=float(cfg["dropout"]),
            ae_best_pt=None,
        )

    return run_image_classifier_suite(
        npz_data=npz_data,
        results_root=results_root,
        model_name="random_baseline",
        trials=BASELINE_TRIALS,
        model_builder_fn=_build_model,
        num_workers=num_workers,
    )


def run_resnet18_suite(npz_data, results_root, num_workers=2):
    """Run ImageNet-pretrained ResNet-18 Ceiling (compare on TEST ONLY; not a fair rival)."""
    def _build_model(cfg):
        return ResNet18Classifier(
            stem_mode=cfg["stem_mode"],
            dropout=float(cfg["dropout"]),
            pretrained=True,
        )

    return run_image_classifier_suite(
        npz_data=npz_data,
        results_root=results_root,
        model_name="resnet18_ceiling",
        trials=RESNET18_TRIALS,
        model_builder_fn=_build_model,
        num_workers=num_workers,
        extra_meta={"is_ceiling_test_only": True},
    )
