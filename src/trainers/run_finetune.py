# Teammate B runner: Fine-Tune the winning Part A ConvEncoder + classification head.

from src.config import MAX_TRIALS_PER_MODEL
from src.models.classifiers import EncoderClassifier
from src.trainers.train_image_clf import run_image_classifier_suite

# At most 8 trials on 100% labels (varying lr, encoder_lr_scale, dropout, weight_decay).
FINETUNE_TRIALS = [
    {"trial_id": "ft_t01", "lr": 1e-3, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "ft_t02", "lr": 1e-3, "backbone_lr_scale": 0.3, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "ft_t03", "lr": 5e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "ft_t04", "lr": 5e-4, "backbone_lr_scale": 0.5, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "ft_t05", "lr": 3e-4, "backbone_lr_scale": 1.0, "weight_decay": 1e-4, "dropout": 0.2, "batch_size": 128},
    {"trial_id": "ft_t06", "lr": 3e-4, "backbone_lr_scale": 0.3, "weight_decay": 1e-3, "dropout": 0.3, "batch_size": 128},
    {"trial_id": "ft_t07", "lr": 1e-3, "backbone_lr_scale": 0.5, "weight_decay": 1e-3, "dropout": 0.4, "batch_size": 64},
    {"trial_id": "ft_t08", "lr": 3e-4, "backbone_lr_scale": 0.5, "weight_decay": 1e-4, "dropout": 0.1, "batch_size": 64},
]

assert len(FINETUNE_TRIALS) <= MAX_TRIALS_PER_MODEL


def run_finetune_suite(npz_data, ae_best_pt, latent_dim, results_root, num_workers=2):
    """Run Fine-Tuned AE Classifier (<=8 trials on 100%, then 3 seeds on 10%)."""
    def _build_model(cfg):
        return EncoderClassifier(
            latent_dim=int(latent_dim),
            dropout=float(cfg["dropout"]),
            ae_best_pt=ae_best_pt,
        )

    return run_image_classifier_suite(
        npz_data=npz_data,
        results_root=results_root,
        model_name="ae_finetune",
        trials=FINETUNE_TRIALS,
        model_builder_fn=_build_model,
        num_workers=num_workers,
    )
