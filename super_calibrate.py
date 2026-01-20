import numpy as np
import torch
from sklearn.metrics import confusion_matrix
import argparse
import copy

def calculate_uar(logits, targets, bias):
    logits_biased = logits + bias
    preds = logits_biased.argmax(dim=1).numpy()
    cm = confusion_matrix(targets, preds)
    with np.errstate(divide='ignore', invalid='ignore'):
        class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-6)
    uar = np.nanmean(class_acc) * 100
    return uar, class_acc, (preds == targets).mean() * 100

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logits', type=str, default='improved_logits.npy')
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()

    print(f"Loading {args.logits}...")
    data = np.load(args.logits, allow_pickle=True).item()
    logits = torch.tensor(data['logits'])
    targets = data['targets']
    
    num_classes = logits.shape[1]
    
    # 1. Initial State
    current_bias = torch.zeros(num_classes)
    best_uar, best_recalls, best_war = calculate_uar(logits, targets, current_bias)
    
    print(f"Initial UAR: {best_uar:.3f}% | WAR: {best_war:.3f}%")
    
    # 2. Optimization Loop (Hill Climbing with Momentum)
    best_overall_bias = current_bias.clone()
    
    print(f"\n=> Running Super Calibration for {args.steps} steps...")
    
    lr = 0.5
    for step in range(args.steps):
        # Propose a change
        # Higher probability of changing classes with low recall
        noise = torch.randn(num_classes) * lr
        
        # Heuristic: focus more on classes doing poorly
        for i in range(num_classes):
            if best_recalls[i] < (best_uar / 100.0):
                noise[i] += lr * 0.5 # Push up
            else:
                noise[i] -= lr * 0.2 # Slightly push down
        
        trial_bias = best_overall_bias + noise
        trial_uar, trial_recalls, trial_war = calculate_uar(logits, targets, trial_bias)
        
        if trial_uar > best_uar:
            best_uar = trial_uar
            best_recalls = trial_recalls
            best_war = trial_war
            best_overall_bias = trial_bias.clone()
            if step % 100 == 0:
                print(f"Step {step}: New Best UAR = {best_uar:.3f}%")
        
        # Annealing LR
        lr *= 0.999
        if lr < 0.001: lr = 0.1

    print("\n" + "="*60)
    print(f"[SUPER CALIBRATION FINAL RESULTS]")
    print(f"Best UAR: {best_uar:.3f}%")
    print(f"Corresponding WAR: {best_war:.3f}%")
    print(f"Best Bias: {best_overall_bias.tolist()}")
    
    class_names = ['Neutrality', 'Enjoyment', 'Confusion', 'Fatigue', 'Distraction.']
    print("\nPer-class Recall:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {best_recalls[i]*100:.2f}%")
    print("="*60)
    
    # Save
    np.save('super_bias.npy', best_overall_bias.numpy())

if __name__ == "__main__":
    main()
