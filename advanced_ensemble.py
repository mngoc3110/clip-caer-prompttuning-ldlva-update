#!/usr/bin/env python3
"""
Advanced Class-Aware Ensemble Script (Solution 1)

This script implements the "Class-Aware Ensemble" strategy.
It mixes the probabilities of a Baseline model and an Improved model
based on per-class weights.

Usage:
    python advanced_ensemble.py --baseline outputs/baseline/model_best.pth \
                                --improved outputs/improved/model_best.pth \
                                --mix-weights 0.7 0.0 0.0 0.0 0.0 0.0 0.0 \
                                --test-annotation RAER/annotation/test.txt \
                                --gpu mps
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

def get_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_targets = []
    
    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Inference"):
            if batch_data is None or (isinstance(batch_data, torch.Tensor) and batch_data.numel() == 0):
                continue

            images_face, images_body, target = batch_data
            images_face = images_face.to(device)
            images_body = images_body.to(device)
            target = target.to(device)

            output = model(images_face, images_body)
            logits = output['logits']
            
            all_logits.append(logits.cpu())
            all_targets.append(target.cpu())

    return torch.cat(all_logits), torch.cat(all_targets)

def main():
    parser = argparse.ArgumentParser(description='Advanced Class-Aware Ensemble')

    # Models
    parser.add_argument('--baseline', type=str, required=True, help='Path to Baseline model checkpoint')
    parser.add_argument('--improved', type=str, required=True, help='Path to Improved model checkpoint')
    
    # Mixing weights
    # Default: Trust baseline 70% for Class 0 (Neutral), 0% for others (trust Improved model fully)
    parser.add_argument('--mix-weights', nargs='+', type=float, 
                        default=[0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        help='Mixing weights for Baseline model per class (0.0 to 1.0). ' 
                             '1.0 means use only Baseline for this class. ' 
                             '0.0 means use only Improved for this class.')

    # Data
    parser.add_argument('--root-dir', type=str, default='', help='Root directory')
    parser.add_argument('--test-annotation', type=str, required=True, help='Path to test annotation file')
    
    # Model config (assumed shared between models for simplicity, or we load config from logs)
    # Note: We assume both models share the same architecture config passed here.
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
    
    # Bounding Boxes
    parser.add_argument('--bounding-box-face', type=str, default='RAER/bounding_box/face.json')
    parser.add_argument('--bounding-box-body', type=str, default='RAER/bounding_box/body.json')

    # Device
    parser.add_argument('--gpu', type=str, default='0', help='GPU id or "mps" or "cpu"')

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

    # Load Data
    # Temporarily set train/val annotation to test to avoid loading unused data
    args.train_annotation = args.test_annotation
    args.val_annotation = args.test_annotation
    args.use_weighted_sampler = 'False'
    
    class_names, input_text = get_class_info(args)
    _, _, test_loader = build_dataloaders(args)

    # ---------------------------------------------------------
    # 1. Load Baseline
    # ---------------------------------------------------------
    print(f"\n=> Loading Baseline: {args.baseline}")
    model_b = build_model(args, input_text)
    checkpoint_b = torch.load(args.baseline, map_location=device, weights_only=False)
    model_b.load_state_dict(checkpoint_b['state_dict'])
    model_b = model_b.to(device)
    
    logits_b, targets = get_logits(model_b, test_loader, device)
    probs_b = torch.softmax(logits_b, dim=1)
    
    # Free memory
    del model_b
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---------------------------------------------------------
    # 2. Load Improved
    # ---------------------------------------------------------
    print(f"\n=> Loading Improved: {args.improved}")
    model_i = build_model(args, input_text)
    checkpoint_i = torch.load(args.improved, map_location=device, weights_only=False)
    model_i.load_state_dict(checkpoint_i['state_dict'])
    model_i = model_i.to(device)

    logits_i, _ = get_logits(model_i, test_loader, device)
    probs_i = torch.softmax(logits_i, dim=1)

    # Free memory
    del model_i
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---------------------------------------------------------
    # 3. Apply Class-Aware Mixing
    # ---------------------------------------------------------
    print("\n=> Applying Class-Aware Mixing...")
    num_classes = probs_b.shape[1]
    weights = torch.tensor(args.mix_weights, dtype=torch.float32)
    
    if len(weights) != num_classes:
        print(f"Warning: Provided {len(weights)} weights but model has {num_classes} classes.")
        print("Padding or truncating weights to match.")
        if len(weights) < num_classes:
            weights = torch.cat([weights, torch.zeros(num_classes - len(weights))])
        else:
            weights = weights[:num_classes]

    print(f"   Mixing Weights (Baseline importance): {weights.tolist()}")
    
    # Broadcasting weights: [1, C]
    weights = weights.view(1, -1)
    
    # Formula: P_final = w * P_baseline + (1 - w) * P_improved
    probs_final = weights * probs_b + (1.0 - weights) * probs_i
    
    preds = probs_final.argmax(dim=1).numpy()
    targets_np = targets.numpy()

    # ---------------------------------------------------------
    # 4. Evaluation
    # ---------------------------------------------------------
    cm = confusion_matrix(targets_np, preds)
    war = (preds == targets_np).mean() * 100
    class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-6)
    uar = np.nanmean(class_acc) * 100

    print("\n" + "="*60)
    print(f"[HYBRID ENSEMBLE RESULTS]")
    print(f"WAR: {war:.3f}%")
    print(f"UAR: {uar:.3f}%")
    print("="*60)
    
    print("\nPer-class Recall:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {class_acc[i]*100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(targets_np, preds, target_names=class_names))

if __name__ == '__main__':
    main()
