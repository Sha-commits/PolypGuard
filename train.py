import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Subset

from src.config import CONFIG
from src.dataset import create_stratified_dataloaders
from src.models.zoom_decam import ZoomNextDECAM
from src.utils.metrics import binary_metrics
from src.utils.reproducibility import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train PolypGuard using a seeded split from class folders'
    )
    parser.add_argument('--hyper-kvasir', default='data/Hyper-Kvasir')
    parser.add_argument('--checkpoint-dir', default='checkpoints')
    parser.add_argument('--epochs', type=int, default=CONFIG.epochs)
    parser.add_argument('--batch-size', type=int, default=CONFIG.batch_size)
    parser.add_argument('--seed', type=int, default=CONFIG.seed)
    parser.add_argument('--learning-rate', type=float, default=CONFIG.learning_rate)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--resume-global', action='store_true')
    return parser.parse_args()


def class_weights_from_training_data(train_loader, device):
    train_dataset = train_loader.dataset
    if isinstance(train_dataset, Subset):
        labels = torch.tensor(train_dataset.dataset.labels, dtype=torch.long)
        labels = labels[torch.as_tensor(train_dataset.indices, dtype=torch.long)]
    else:
        labels = torch.tensor(train_dataset.labels, dtype=torch.long)
    counts = torch.bincount(labels, minlength=CONFIG.num_classes).float()
    if torch.any(counts == 0):
        raise ValueError(f'Training split must contain both classes; counts={counts.tolist()}')
    weights = 1.0 / counts
    print(f'Training class counts (non-polyp, polyp): {counts.to(torch.int64).tolist()}')
    print(f'Weighted cross-entropy weights: {weights.tolist()}')
    return weights.to(device)


def validation_threshold(model, val_loader, device):
    scores = []
    model.global_model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            images = batch['image'].to(device, non_blocking=True)
            output = model.global_model(images)
            entropy = -(
                output['probabilities'] * torch.log(output['probabilities'] + 1e-8)
            ).sum(dim=1)
            uncertainty = output['uncertainty_map'].mean(dim=(1, 2, 3))
            score = CONFIG.entropy_weight * entropy + CONFIG.uncertainty_weight * uncertainty
            scores.extend(score.detach().cpu().numpy().tolist())

    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError('Validation split is empty; cannot determine refinement threshold')
    return float(scores.mean() + CONFIG.dynamic_threshold_scale * scores.std())


def evaluate_swin(model, val_loader, device):
    labels = []
    predictions = []
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            images = batch['image'].to(device, non_blocking=True)
            targets = batch['label'].to(device, non_blocking=True)
            output = model.global_model(images)
            labels.extend(targets.cpu().numpy().tolist())
            predictions.extend(output['logits'].argmax(dim=1).cpu().numpy().tolist())
            probabilities.extend(output['probabilities'][:, 1].cpu().numpy().tolist())
    return binary_metrics(labels, predictions, probabilities)['f1']


def evaluate_polypguard(model, val_loader, device, threshold):
    model.zoom_entropy_threshold = threshold
    model.zoomnext_local.zoom_entropy_threshold = threshold
    labels = []
    predictions = []
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            images = batch['image'].to(device, non_blocking=True)
            targets = batch['label'].to(device, non_blocking=True)
            output = model(images)
            labels.extend(targets.cpu().numpy().tolist())
            predictions.extend(output['final_prediction'].cpu().numpy().tolist())
            probabilities.extend(
                output['logits_final'].softmax(dim=1)[:, 1].cpu().numpy().tolist()
            )
    return binary_metrics(labels, predictions, probabilities)['f1']


def train_swin(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    learning_rate,
    checkpoint_dir,
    gradient_accumulation=1,
    amp=False,
):
    global_model = model.global_model
    for parameter in global_model.backbone.parameters():
        parameter.requires_grad = False
    if hasattr(global_model.backbone, 'layers'):
        for parameter in global_model.backbone.layers[-1].parameters():
            parameter.requires_grad = True

    trainable = [parameter for parameter in global_model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights_from_training_data(train_loader, device)
    )
    use_amp = amp and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_f1 = -1.0
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / 'Swin_DECAM_finetuned.pth'

    for epoch in range(epochs):
        global_model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(
            tqdm(train_loader, desc=f'Global stage epoch {epoch + 1}/{epochs}')
        ):
            images = batch['image'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = global_model(images)
                loss = criterion(output['logits'], labels) / gradient_accumulation
            scaler.scale(loss).backward()
            running_loss += loss.item() * gradient_accumulation
            if (batch_idx + 1) % gradient_accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if len(train_loader) % gradient_accumulation:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_f1 = evaluate_swin(model, val_loader, device)
        print(
            f'Global epoch [{epoch + 1}/{epochs}] '
            f'loss={running_loss / max(len(train_loader), 1):.6f} val_f1={val_f1:.4f}'
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'model_state': global_model.state_dict(),
                'config': CONFIG.__dict__,
                'best_val_f1': best_f1,
                'epoch': epoch + 1,
            }, checkpoint_path)

    return checkpoint_path


def train_local(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    learning_rate,
    checkpoint_dir,
    gradient_accumulation=1,
    amp=False,
):
    for name, parameter in model.named_parameters():
        parameter.requires_grad = 'zoomnext_local' in name
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights_from_training_data(train_loader, device)
    )
    use_amp = amp and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_f1 = -1.0
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / 'Zoom_DECAM_local_finetuned.pth'

    for epoch in range(epochs):
        model.train()
        model.global_model.eval()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(
            tqdm(train_loader, desc=f'Local stage epoch {epoch + 1}/{epochs}')
        ):
            images = batch['image'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(images, force_zoom=True)
                loss = criterion(output['logits_final'], labels)
                if not loss.requires_grad:
                    raise RuntimeError(
                        'Local-stage loss is disconnected from trainable parameters; '
                        'verify that ZoomNeXt refinement is active.'
                    )
                loss = loss / gradient_accumulation

            scaler.scale(loss).backward()
            running_loss += loss.item() * gradient_accumulation
            if (batch_idx + 1) % gradient_accumulation == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        if len(train_loader) % gradient_accumulation:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        threshold = validation_threshold(model, val_loader, device)
        val_f1 = evaluate_polypguard(model, val_loader, device, threshold)
        print(
            f'Local epoch [{epoch + 1}/{epochs}] '
            f'loss={running_loss / max(len(train_loader), 1):.6f} '
            f'val_f1={val_f1:.4f} threshold={threshold:.6f}'
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'model_state': model.state_dict(),
                'config': CONFIG.__dict__,
                'best_val_f1': best_f1,
                'threshold': threshold,
                'epoch': epoch + 1,
            }, checkpoint_path)

    return checkpoint_path


def main():
    args = parse_args()
    if args.gradient_accumulation < 1:
        raise ValueError('--gradient-accumulation must be at least 1')
    seed_everything(args.seed)

    data_root = Path(args.hyper_kvasir)
    if not data_root.is_dir():
        raise FileNotFoundError(f'Dataset root not found: {data_root}')
    if not any((data_root / alias).is_dir() for alias in ('polyp', 'polyps', 'polyp-positive')):
        raise FileNotFoundError(f'Polyp class folder not found under {data_root}')
    if not any((data_root / alias).is_dir() for alias in ('non-polyp', 'nonpolyp', 'non_polyp', 'normal')):
        raise FileNotFoundError(f'Non-polyp class folder not found under {data_root}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    train_loader, val_loader, test_loader = create_stratified_dataloaders(
        str(data_root),
        batch_size=args.batch_size,
        img_size=CONFIG.img_size,
        seed=args.seed,
    )
    print(f'Split sizes (train, validation, test): {len(train_loader.dataset)}, '
          f'{len(val_loader.dataset)}, {len(test_loader.dataset)}')
    checkpoint_dir = Path(args.checkpoint_dir)
    global_checkpoint = checkpoint_dir / 'Swin_DECAM_finetuned.pth'

    if args.resume_global and not global_checkpoint.is_file():
        raise FileNotFoundError(
            f'Cannot resume local stage; Swin checkpoint not found: {global_checkpoint}'
        )

    model = ZoomNextDECAM(
        num_classes=CONFIG.num_classes,
        img_size=CONFIG.img_size,
        num_regions=CONFIG.num_regions,
        region_size=CONFIG.region_size,
        pretrained=True,
        global_pretrained=not args.resume_global,
        zoom_entropy_threshold=CONFIG.fallback_dynamic_threshold,
    ).to(device)

    if args.resume_global:
        print(f'Resuming from completed Swin stage: {global_checkpoint}')
    else:
        train_swin(
            model,
            train_loader,
            val_loader,
            device,
            args.epochs,
            args.learning_rate,
            checkpoint_dir,
            args.gradient_accumulation,
            args.amp,
        )

    checkpoint = torch.load(global_checkpoint, map_location=device)
    model.global_model.load_state_dict(checkpoint['model_state'], strict=False)
    train_local(
        model,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.learning_rate,
        checkpoint_dir,
        args.gradient_accumulation,
        args.amp,
    )


if __name__ == '__main__':
    main()
