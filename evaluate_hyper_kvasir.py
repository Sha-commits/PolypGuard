import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.config import CONFIG
from src.dataset import create_stratified_dataloaders
from src.models.zoom_decam import ZoomNextDECAM
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PolypGuard on a seeded Hyper-Kvasir split")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/hyper_kvasir_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    train_loader, val_loader, test_loader = create_stratified_dataloaders(
        args.dataset,
        batch_size=args.batch_size,
        img_size=CONFIG.img_size,
        seed=args.seed,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ZoomNextDECAM(
        num_classes=CONFIG.num_classes,
        img_size=CONFIG.img_size,
        num_regions=CONFIG.num_regions,
        region_size=CONFIG.region_size,
        pretrained=True,
        global_pretrained=True,
        zoom_entropy_threshold=CONFIG.fallback_dynamic_threshold,
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Complete both training stages before evaluation."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"], strict=False)
    model.eval()

    if args.threshold is not None:
        threshold = float(args.threshold)
    elif "threshold" in checkpoint:
        threshold = float(checkpoint["threshold"])
    else:
        combined_scores = []
        with torch.inference_mode():
            for batch in val_loader:
                images = batch["image"].to(device)
                output = model.global_model(images)
                entropy = -(output["probabilities"] * torch.log(output["probabilities"] + 1e-8)).sum(dim=1)
                uncertainty = output["uncertainty_map"].mean(dim=(1, 2, 3))
                combined = CONFIG.entropy_weight * entropy + CONFIG.uncertainty_weight * uncertainty
                combined_scores.extend(combined.detach().cpu().numpy())

        combined_scores = np.asarray(combined_scores)
        threshold = float(combined_scores.mean() + CONFIG.dynamic_threshold_scale * combined_scores.std())

    model.zoom_entropy_threshold = threshold
    model.zoomnext_local.zoom_entropy_threshold = threshold

    labels = []
    predictions = []
    probabilities = []
    swin_predictions = []
    swin_probabilities = []
    zoom_flags = []
    combined_scores = []

    test_paths = [
        test_loader.dataset.dataset.images[index]
        for index in test_loader.dataset.indices
    ]

    with torch.inference_mode():
        for batch in test_loader:
            images = batch["image"].to(device)
            batch_labels = batch["label"].to(device)
            output = model(images)

            labels.extend(batch_labels.detach().cpu().numpy().tolist())
            predictions.extend(output["final_prediction"].detach().cpu().numpy().tolist())
            probabilities.extend(output["logits_final"].softmax(dim=1)[:, 1].detach().cpu().numpy().tolist())
            swin_predictions.extend(output["global_prediction"].detach().cpu().numpy().tolist())
            swin_probabilities.extend(output["global_probs"][:, 1].detach().cpu().numpy().tolist())
            zoom_flags.extend(output["zoom_applied"].detach().cpu().numpy().astype(int).tolist())
            combined_scores.extend(output["combined_uncertainty_score"].detach().cpu().numpy().tolist())

    def summarize(preds, probs):
        metrics = binary_metrics(labels, preds, probs)
        confusion = metrics.pop("confusion_matrix").tolist()
        tn, fp = confusion[0][0], confusion[0][1]
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        metrics.update({
            "specificity": specificity,
            "balanced_accuracy": float((metrics["recall"] + specificity) / 2.0),
            "confusion_matrix": confusion,
        })
        return metrics

    swin_metrics = summarize(swin_predictions, swin_probabilities)
    polypguard_metrics = summarize(predictions, probabilities)

    results = {
        "threshold": threshold,
        "dataset_size": len(labels),
        "zoom_activation_rate": float(np.mean(zoom_flags)),
        "accuracy": polypguard_metrics["accuracy"],
        "precision": polypguard_metrics["precision"],
        "recall": polypguard_metrics["recall"],
        "specificity": polypguard_metrics["specificity"],
        "f1": polypguard_metrics["f1"],
        "balanced_accuracy": polypguard_metrics["balanced_accuracy"],
        "auc": polypguard_metrics["auc"],
        "confusion_matrix": polypguard_metrics["confusion_matrix"],
        "table4": {
            "swin_only": swin_metrics,
            "two_stage": polypguard_metrics,
        },
        "table5_proposed": {
            "study": "Our Study - PolypGuard",
            "model": "Two-stage Transformer (Global Swin + ZoomNeXt)",
            "accuracy": polypguard_metrics["accuracy"],
            "precision": polypguard_metrics["precision"],
            "recall": polypguard_metrics["recall"],
            "f1": polypguard_metrics["f1"],
        },
        "device": device,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    prediction_path = output_path.parent / "hyper_kvasir_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image",
                "label",
                "swin_prediction",
                "swin_probability_polyp",
                "prediction",
                "probability_polyp",
                "zoom_applied",
                "combined_score",
            ),
        )
        writer.writeheader()
        for index, path in enumerate(test_paths):
            writer.writerow({
                "image": path,
                "label": labels[index],
                "swin_prediction": swin_predictions[index],
                "swin_probability_polyp": swin_probabilities[index],
                "prediction": predictions[index],
                "probability_polyp": probabilities[index],
                "zoom_applied": zoom_flags[index],
                "combined_score": combined_scores[index],
            })

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
