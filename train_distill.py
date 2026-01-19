# train_distill.py
import argparse
import datetime
import os
import random
import shutil
import time

import matplotlib
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import warnings
from trainer import Trainer
from distillation_trainer import DistillationTrainer
from utils.loss import *
from utils.utils import *
from utils.builders import *

# Ignore specific warnings
warnings.filterwarnings("ignore", category=UserWarning)
matplotlib.use('Agg')

# ==================== Argument Parser ====================
parser = argparse.ArgumentParser(description='Distillation Training for RAER')

# --- Experiment ---
parser.add_argument('--exper-name', type=str, default='distill_test', help='Experiment name')
parser.add_argument('--dataset', type=str, default='RAER')
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--workers', type=int, default=4)
parser.add_argument('--seed', type=int, default=42)

# --- Distillation Specific ---
parser.add_argument('--teacher-checkpoint', type=str, required=True, help='Path to Teacher model checkpoint (Minority Expert)')
parser.add_argument('--dist-lambda', type=float, default=2.0, help='Weight for KL Divergence loss')
parser.add_argument('--dist-temp', type=float, default=2.0, help='Temperature for Distillation')

# --- Data & Path ---
parser.add_argument('--root-dir', type=str, default='', help='Root directory')
parser.add_argument('--train-annotation', type=str, default='RAER/annotation/train.txt')
parser.add_argument('--val-annotation', type=str, default='RAER/annotation/test.txt') # Distill usually on small set or train set? Usually train. 
parser.add_argument('--test-annotation', type=str, default='RAER/annotation/test.txt') # Added for compatibility with builders.py
parser.add_argument('--clip-path', type=str, default='ViT-B/32')
parser.add_argument('--bounding-box-face', type=str, default='RAER/bounding_box/face.json')
parser.add_argument('--bounding-box-body', type=str, default="RAER/bounding_box/body.json")
parser.add_argument('--data-percentage', type=float, default=1.0)

# --- Training Control ---
parser.add_argument('--epochs', type=int, default=10, help='Usually fewer epochs needed for fine-tuning')
parser.add_argument('--batch-size', type=int, default=8)
parser.add_argument('--print-freq', type=int, default=10)

# --- Optimizer ---
parser.add_argument('--lr', type=float, default=1e-5, help='Low LR for fine-tuning')
parser.add_argument('--lr-image-encoder', type=float, default=1e-6)
parser.add_argument('--lr-prompt-learner', type=float, default=1e-5)
parser.add_argument('--weight-decay', type=float, default=1e-4)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--milestones', nargs='+', type=int, default=[5, 8])
parser.add_argument('--gamma', type=float, default=0.1)

# --- Model ---
parser.add_argument('--text-type', default='class_descriptor')
parser.add_argument('--temporal-layers', type=int, default=1)
parser.add_argument('--contexts-number', type=int, default=12)
parser.add_argument('--class-token-position', type=str, default="end")
parser.add_argument('--class-specific-contexts', type=str, default='True')
parser.add_argument('--load_and_tune_prompt_learner', type=str, default='True')
parser.add_argument('--num-segments', type=int, default=16)
parser.add_argument('--duration', type=int, default=1)
parser.add_argument('--image-size', type=int, default=224)

# --- Loss ---
parser.add_argument('--lambda-mi', type=float, default=1.0)
parser.add_argument('--lambda-dc', type=float, default=1.0)
parser.add_argument('--mi-warmup', type=int, default=0)
parser.add_argument('--mi-ramp', type=int, default=0)
parser.add_argument('--dc-warmup', type=int, default=0)
parser.add_argument('--dc-ramp', type=int, default=0)
parser.add_argument('--label-smoothing', type=float, default=0.0)
parser.add_argument('--semantic-smoothing', type=str, default='True')
parser.add_argument('--smoothing-temp', type=float, default=0.1)
parser.add_argument('--use-amp', type=str, default='True')
parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
parser.add_argument('--use-weighted-sampler', type=str, default='True') # Often good to keep balancing sampler


def setup_environment(args):
    if args.gpu == 'mps':
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    elif args.gpu == 'cpu':
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")
    args.device = device
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed) if torch.cuda.is_available() else None
    cudnn.benchmark = True
    return args

def main():
    args = parser.parse_args()
    args = setup_environment(args)
    
    # Paths
    now = datetime.datetime.now()
    args.name = args.exper_name + now.strftime("-[%m-%d]-[%H:%M]")
    args.output_path = os.path.join("outputs", args.name)
    os.makedirs(args.output_path, exist_ok=True)
    
    # Logging
    log_txt_path = os.path.join(args.output_path, 'log.txt')
    with open(log_txt_path, 'w') as f:
        for k, v in vars(args).items():
            f.write(f'{k} = {v}\n')
            
    class_names, input_text = get_class_info(args)
    
    # 1. Build Student Model (Initialized from Teacher checkpoint or Scratch? Usually from Teacher)
    print(f"=> Building Student Model (same as teacher initially)...")
    student_model = build_model(args, input_text)
    
    # Load checkpoint into student
    print(f"=> Loading checkpoint into Student: {args.teacher_checkpoint}")
    ckpt = torch.load(args.teacher_checkpoint, map_location=args.device, weights_only=False)
    student_model.load_state_dict(ckpt['state_dict'], strict=False)
    student_model = student_model.to(args.device)
    
    # 2. Build Teacher Model
    print(f"=> Building Teacher Model...")
    teacher_model = build_model(args, input_text)
    teacher_model.load_state_dict(ckpt['state_dict'], strict=False)
    teacher_model = teacher_model.to(args.device)
    teacher_model.eval()
    
    # Data
    train_loader, val_loader, _ = build_dataloaders(args)
    
    # Optimizer (Use lower LR as defined in args)
    optimizer = torch.optim.SGD([
        {"params": student_model.temporal_net.parameters(), "lr": args.lr},
        {"params": student_model.temporal_net_body.parameters(), "lr": args.lr},
        {"params": student_model.image_encoder.parameters(), "lr": args.lr_image_encoder},
        {"params": student_model.prompt_learner.parameters(), "lr": args.lr_prompt_learner},
        {"params": student_model.project_fc.parameters(), "lr": args.lr_image_encoder}
    ], momentum=args.momentum, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)
    
    # Loss
    criterion = build_criterion(args, mi_estimator=student_model.mi_estimator, num_classes=len(class_names)).to(args.device)
    
    # Trainer
    trainer = DistillationTrainer(
        student_model, teacher_model, criterion, optimizer, scheduler, args.device, log_txt_path,
        use_amp=(args.use_amp == 'True'),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dist_lambda=args.dist_lambda,
        dist_temp=args.dist_temp
    )
    
    best_uar = 0.0
    
    print("=> Starting Distillation Training...")
    for epoch in range(args.epochs):
        train_war, train_uar, train_loss, train_cm = trainer.train_epoch(train_loader, epoch)
        print(f"Train Epoch {epoch}: WAR={train_war:.2f}%, UAR={train_uar:.2f}%")
        
        war, uar, loss, cm = trainer.validate(val_loader, str(epoch))
        scheduler.step()
        
        if uar > best_uar:
            best_uar = uar
            torch.save({
                'epoch': epoch,
                'state_dict': student_model.state_dict(),
                'best_uar': best_uar
            }, os.path.join(args.output_path, 'model_best.pth'))
            
        print(f"Valid Epoch {epoch}: WAR={war:.2f}%, UAR={uar:.2f}%")

if __name__ == '__main__':
    main()
