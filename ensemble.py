#!/usr/bin/env python3
"""
Ensemble Evaluation Script

Usage:
    python ensemble.py --checkpoints checkpoint1.pth checkpoint2.pth checkpoint3.pth \
                       --weights 0.4 0.3 0.3 \
                       --test-annotation ./RAER/annotation/test.txt \
                       --gpu mps

Features:
    - Supports weighted averaging of multiple models
    - Supports different ensemble strategies (mean, voting, weighted_mean)
    - Test-Time Augmentation (TTA) support
"""

import argparse
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.builders import build_model, get_class_info, build_dataloaders
from utils.utils import computer_uar_war


# ============================================================
# ENSEMBLE STRATEGIES
# ============================================================

def ensemble_mean(logits_list):
    """Average logits from multiple models."""
    return torch.stack(logits_list).mean(dim=0)


def ensemble_weighted_mean(logits_list, weights):
    """Weighted average of logits."""
    weights = torch.tensor(weights, device=logits_list[0].device)
    weights = weights / weights.sum()  # Normalize
    stacked = torch.stack(logits_list)
    return (stacked * weights.view(-1, 1, 1)).sum(dim=0)


def ensemble_voting(logits_list):
    """Majority voting on predictions."""
    preds_list = [logits.argmax(dim=-1) for logits in logits_list]
    stacked_preds = torch.stack(preds_list)  # [num_models, batch_size]
    # Get mode (most frequent prediction)
    voted_preds, _ = torch.mode(stacked_preds, dim=0)
    return voted_preds


# ============================================================
# TEST-TIME AUGMENTATION (TTA)
# ============================================================

def apply_tta(model, images_face, images_body, device, num_augments=3):
    """
    Apply Test-Time Augmentation.

    Strategies:
        - Original
        - Horizontal flip
        - Small random crops
    """
    logits_list = []

    # Original
    with torch.no_grad():
        output = model(images_face, images_body)
        logits_list.append(output['logits'])

    # Horizontal flip
    if num_augments >= 2:
        images_face_flip = torch.flip(images_face, dims=[-1])
        images_body_flip = torch.flip(images_body, dims=[-1])
        with torch.no_grad():
            output = model(images_face_flip, images_body_flip)
            logits_list.append(output['logits'])

    # Additional augmentations can be added here
    # For now, average the logits
    avg_logits = torch.stack(logits_list).mean(dim=0)
    return avg_logits


# ============================================================
# ENSEMBLE EVALUATION
# ============================================================

def evaluate_ensemble(models, test_loader, device, strategy='weighted_mean', weights=None, use_tta=False, num_augments=3):
    """
    Evaluate ensemble of models on test set.

    Args:
        models: List of models
        test_loader: DataLoader for test set
        device: Device to run on
        strategy: 'mean', 'weighted_mean', or 'voting'
        weights: Weights for weighted_mean (if None, use equal weights)
        use_tta: Whether to use Test-Time Augmentation
        num_augments: Number of TTA augmentations

    Returns:
        predictions, targets, war, uar
    """
    for model in models:
        model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_data in tqdm(test_loader, desc="Evaluating Ensemble"):
            if batch_data is None or (isinstance(batch_data, torch.Tensor) and batch_data.numel() == 0):
                continue

            images_face, images_body, target = batch_data
            images_face = images_face.to(device)
            images_body = images_body.to(device)
            target = target.to(device)

            # Collect logits from all models
            logits_list = []
            for model in models:
                if use_tta:
                    logits = apply_tta(model, images_face, images_body, device, num_augments)
                else:
                    output = model(images_face, images_body)
                    logits = output['logits']
                logits_list.append(logits)

            # Ensemble strategy
            if strategy == 'mean':
                ensemble_logits = ensemble_mean(logits_list)
                preds = ensemble_logits.argmax(dim=-1)
            elif strategy == 'weighted_mean':
                if weights is None:
                    weights = [1.0 / len(models)] * len(models)
                ensemble_logits = ensemble_weighted_mean(logits_list, weights)
                preds = ensemble_logits.argmax(dim=-1)
            elif strategy == 'voting':
                preds = ensemble_voting(logits_list)
            else:
                raise ValueError(f"Unknown ensemble strategy: {strategy}")

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate metrics
    cm = confusion_matrix(all_targets, all_preds)
    war = (all_preds == all_targets).mean() * 100

    # UAR (Unweighted Average Recall)
    class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-6)
    uar = np.nanmean(class_acc) * 100

    return all_preds, all_targets, war, uar, cm


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Ensemble Evaluation Script')

    # Model checkpoints
    parser.add_argument('--checkpoints', nargs='+', required=True, help='List of model checkpoint paths')
    parser.add_argument('--weights', nargs='+', type=float, default=None, help='Weights for weighted ensemble (optional)')

    # Data
    parser.add_argument('--root-dir', type=str, default='', help='Root directory')
    parser.add_argument('--test-annotation', type=str, required=True, help='Path to test annotation file')
    parser.add_argument('--bounding-box-face', type=str, default='RAER/bounding_box/face.json')
    parser.add_argument('--bounding-box-body', type=str, default='RAER/bounding_box/body.json')

    # Model config (should match training config)
    parser.add_argument('--clip-path', type=str, default='ViT-B/32', help='CLIP model path')
    parser.add_argument('--dataset', type=str, default='RAER', help='Dataset name')
    parser.add_argument('--num-segments', type=int, default=16)
    parser.add_argument('--duration', type=int, default=1)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--text-type', type=str, default='class_descriptor')
    parser.add_argument('--contexts-number', type=int, default=12)
    parser.add_argument('--class-token-position', type=str, default='end')
    parser.add_argument('--class-specific-contexts', type=str, default='True')
    parser.add_argument('--load_and_tune_prompt_learner', type=str, default='True')
    parser.add_argument('--temporal-layers', type=int, default=1)
    parser.add_argument('--data-percentage', type=float, default=1.0)

    # Ensemble settings
    parser.add_argument('--strategy', type=str, default='weighted_mean',
                        choices=['mean', 'weighted_mean', 'voting'],
                        help='Ensemble strategy')
    parser.add_argument('--use-tta', type=str, default='False', choices=['True', 'False'],
                        help='Use Test-Time Augmentation')
    parser.add_argument('--num-augments', type=int, default=3, help='Number of TTA augmentations')

    # Device
    parser.add_argument('--gpu', type=str, default='0', help='GPU id or "mps" or "cpu"')

    # Output
    parser.add_argument('--output-dir', type=str, default='./ensemble_results', help='Output directory')

    args = parser.parse_args()

    # Setup device
    if args.gpu == 'mps':
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    elif args.gpu == 'cpu':
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get class info
    class_names, input_text = get_class_info(args)

    # Load models
    print(f"\n=> Loading {len(args.checkpoints)} models...")
    models = []
    for i, ckpt_path in enumerate(args.checkpoints):
        print(f"   [{i+1}/{len(args.checkpoints)}] Loading {ckpt_path}")
        model = build_model(args, input_text)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model = model.to(device)
        model.eval()
        models.append(model)

    print(f"=> {len(models)} models loaded successfully!")

    # Build dataloader (we only need test loader)
    # Temporarily set train_annotation to test_annotation to avoid loading unnecessary data
    original_train_annotation = args.test_annotation
    args.train_annotation = args.test_annotation
    args.val_annotation = args.test_annotation
    args.use_weighted_sampler = 'False'  # Don't use sampler for test

    from utils.builders import build_dataloaders
    _, _, test_loader = build_dataloaders(args)

    # Evaluate ensemble
    use_tta = (args.use_tta == 'True')
    print(f"\n=> Evaluating Ensemble...")
    print(f"   Strategy: {args.strategy}")
    if args.strategy == 'weighted_mean' and args.weights:
        print(f"   Weights: {args.weights}")
    if use_tta:
        print(f"   Using TTA with {args.num_augments} augmentations")

    preds, targets, war, uar, cm = evaluate_ensemble(
        models, test_loader, device,
        strategy=args.strategy,
        weights=args.weights,
        use_tta=use_tta,
        num_augments=args.num_augments
    )

    # Print results
    print("\n" + "="*60)
    print(f"[ENSEMBLE RESULTS]")
    print(f"WAR: {war:.3f}%")
    print(f"UAR: {uar:.3f}%")
    print("="*60)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nPer-class Recall:")
    class_recall = cm.diagonal() / (cm.sum(axis=1) + 1e-6)
    for i, name in enumerate(class_names):
        print(f"  {name}: {class_recall[i]*100:.2f}%")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(targets, preds, target_names=class_names))

    # Save results
    results_file = os.path.join(args.output_dir, 'ensemble_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Ensemble Strategy: {args.strategy}\n")
        if args.weights:
            f.write(f"Weights: {args.weights}\n")
        f.write(f"Use TTA: {use_tta}\n")
        f.write(f"Checkpoints:\n")
        for ckpt in args.checkpoints:
            f.write(f"  - {ckpt}\n")
        f.write(f"\nWAR: {war:.3f}%\n")
        f.write(f"UAR: {uar:.3f}%\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(targets, preds, target_names=class_names))

    print(f"\n=> Results saved to {results_file}")


if __name__ == '__main__':
    main()
