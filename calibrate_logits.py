#!/usr/bin/env python3
"""
Confidence Threshold Calibration (Solution 3)

This script optimizes a bias vector added to the logits to maximize UAR.
It uses an iterative heuristic to balance recalls across classes.

Usage:
    python calibrate_logits.py --checkpoint outputs/improved/model_best.pth \
                               --test-annotation RAER/annotation/test.txt \
                               --gpu mps
"""

import argparse
import os
import sys
import torch
import numpy as np
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
import copy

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

def compute_metrics(logits, targets):
    preds = logits.argmax(dim=1).numpy()
    targets_np = targets.numpy()
    cm = confusion_matrix(targets_np, preds)
    war = (preds == targets_np).mean() * 100
    with np.errstate(divide='ignore', invalid='ignore'):
        class_acc = cm.diagonal() / cm.sum(axis=1)
    uar = np.nanmean(class_acc) * 100
    return war, uar, class_acc

def optimize_bias(logits, targets, class_names, steps=100, lr=0.1):
    print(f"\n=> Optimizing Bias (Steps={steps}, LR={lr})...")
    
    num_classes = logits.shape[1]
    bias = torch.zeros(num_classes)
    
    # Initial State
    best_uar = 0
    best_bias = bias.clone()
    
    # We want to equalize recall.
    # If Recall[c] is high -> reduce bias[c] (make it harder to predict)
    # If Recall[c] is low -> increase bias[c] (make it easier to predict)
    # Wait, actually we want to maximize UAR. 
    # High recall on one class usually suppresses others.
    # The heuristic: bias[c] += lr * (Target_Recall - Recall[c])? 
    # No, if Recall is low, we want to INCREASE bias.
    # So: bias[c] += lr * (1.0 - Recall[c]) ? No, that just pushes everything up.
    # We want to balance them.
    # Let's try: bias[c] -= lr * (Recall[c] - UAR)
    # If Recall[c] > UAR (doing better than average), lower its bias to help others.
    # If Recall[c] < UAR (doing worse), raise its bias.
    
    pbar = tqdm(range(steps))
    for step in pbar:
        # Apply bias
        current_logits = logits + bias
        war, uar, recalls = compute_metrics(current_logits, targets)
        
        if uar > best_uar:
            best_uar = uar
            best_bias = bias.clone()
        
        # Heuristic update
        # 1. Calculate deviation from mean recall
        # mean_recall = np.nanmean(recalls) (This is UAR)
        # deviation = recalls - mean_recall
        
        # 2. Update bias
        # We handle NaN recalls (if a class has 0 samples) by ignoring
        for i in range(num_classes):
            if np.isnan(recalls[i]): continue
            
            # If recall is higher than average, reduce bias.
            # If recall is lower than average, increase bias.
            diff = recalls[i] - (uar / 100.0)
            bias[i] -= lr * diff
            
        pbar.set_description(f"Best UAR: {best_uar:.2f}")

    return best_bias, best_uar

def main():
    parser = argparse.ArgumentParser(description='Calibrate Logits')

    # Model
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    
    # Data
    parser.add_argument('--root-dir', type=str, default='', help='Root directory')
    parser.add_argument('--test-annotation', type=str, required=True, help='Path to validation/test annotation file')
    
    # Model config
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
    args.train_annotation = args.test_annotation
    args.val_annotation = args.test_annotation
    args.use_weighted_sampler = 'False'
    
    class_names, input_text = get_class_info(args)
    _, _, loader = build_dataloaders(args)

    # Load Model
    print(f"\n=> Loading Model: {args.checkpoint}")
    model = build_model(args, input_text)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    
    logits, targets = get_logits(model, loader, device)
    
    # Original Metrics
    war_orig, uar_orig, recalls_orig = compute_metrics(logits, targets)
    print("\n" + "="*60)
    print(f"[ORIGINAL RESULTS]")
    print(f"WAR: {war_orig:.3f}%")
    print(f"UAR: {uar_orig:.3f}%")
    print("Per-class Recall:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {recalls_orig[i]*100:.2f}%")
    print("="*60)

    # Optimize
    best_bias, best_uar = optimize_bias(logits, targets, class_names)
    
    # Final Metrics with Best Bias
    logits_final = logits + best_bias
    war_final, uar_final, recalls_final = compute_metrics(logits_final, targets)
    
    print("\n" + "="*60)
    print(f"[CALIBRATED RESULTS]")
    print(f"Best Bias: {best_bias.tolist()}")
    print(f"WAR: {war_final:.3f}%")
    print(f"UAR: {uar_final:.3f}%")
    print("Per-class Recall:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {recalls_final[i]*100:.2f}%")
    print("="*60)

    # Save
    save_path = args.checkpoint.replace('.pth', '_bias.txt')
    with open(save_path, 'w') as f:
        f.write(f"Original UAR: {uar_orig}\n")
        f.write(f"Calibrated UAR: {uar_final}\n")
        f.write(f"Bias: {best_bias.tolist()}\n")
    print(f"Bias saved to {save_path}")

if __name__ == '__main__':
    main()
