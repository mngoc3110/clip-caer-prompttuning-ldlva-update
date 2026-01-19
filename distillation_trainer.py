# distillation_trainer.py
import logging
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from utils.utils import AverageMeter, ProgressMeter
from trainer import Trainer

class DistillationTrainer(Trainer):
    """
    Trainer with Knowledge Distillation support.
    """
    def __init__(self, model, teacher_model, criterion, optimizer, scheduler, device, log_txt_path, 
                 use_amp=True, gradient_accumulation_steps=1, dist_lambda=2.0, dist_temp=2.0):
        super().__init__(model, criterion, optimizer, scheduler, device, log_txt_path, use_amp, gradient_accumulation_steps)
        self.teacher_model = teacher_model
        self.teacher_model.eval() # Teacher is always in eval mode
        self.dist_lambda = dist_lambda
        self.dist_temp = dist_temp
        
        # Freeze teacher parameters to be safe
        for param in self.teacher_model.parameters():
            param.requires_grad = False

    def _run_one_epoch(self, loader, epoch_str, is_train=True):
        """Runs one epoch of training or validation with Distillation."""
        if is_train:
            self.model.train()
            self.optimizer.zero_grad()
            prefix = f"Train (Distill) Epoch: [{epoch_str}]"
        else:
            self.model.eval()
            prefix = f"Valid Epoch: [{epoch_str}]"

        losses = AverageMeter('Loss', ':.4e')
        kl_losses = AverageMeter('KL', ':.4e')
        war_meter = AverageMeter('WAR', ':6.2f')
        uar_meter = AverageMeter('UAR', ':6.2f') # Added UAR meter
        progress = ProgressMeter(
            len(loader), 
            [losses, kl_losses, war_meter, uar_meter], 
            prefix=prefix, 
            log_txt_path=self.log_txt_path  
        )

        all_preds = []
        all_targets = []

        context = torch.enable_grad() if is_train else torch.no_grad()
        
        with context:
            for i, batch_data in enumerate(loader):
                if batch_data is None or (isinstance(batch_data, torch.Tensor) and batch_data.numel() == 0):
                    continue
                
                images_face, images_body, target = batch_data
                images_face = images_face.to(self.device)
                images_body = images_body.to(self.device)
                target = target.to(self.device)

                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    # Student Forward
                    output_dict = self.model(images_face, images_body)
                    logits_student = output_dict["logits"]
                    
                    # Original Loss
                    loss_dict = self.criterion(
                        logits_student, 
                        target, 
                        epoch=int(epoch_str) if epoch_str.isdigit() else 0
                    )
                    ce_loss = loss_dict["total"]
                    
                    kl_loss = torch.tensor(0.0).to(self.device)
                    
                    # Distillation Loss (Only in training)
                    if is_train:
                        with torch.no_grad():
                            output_teacher = self.teacher_model(images_face, images_body)
                            logits_teacher = output_teacher["logits"]
                        
                        # KL Divergence
                        # Softmax with Temperature
                        p_teacher = F.softmax(logits_teacher / self.dist_temp, dim=1)
                        logp_student = F.log_softmax(logits_student / self.dist_temp, dim=1)
                        
                        # KL(p_teacher || p_student) = sum(p_teacher * (log_p_teacher - log_p_student))
                        # We use F.kl_div which expects log_target=False (default) takes (input=log_probs, target=probs)
                        # reduction='batchmean' aligns with math definition
                        kl_loss = F.kl_div(logp_student, p_teacher, reduction='batchmean') * (self.dist_temp ** 2)
                        
                        total_loss = ce_loss + self.dist_lambda * kl_loss
                    else:
                        total_loss = ce_loss

                    # Normalize for accumulation
                    if self.accumulation_steps > 1:
                        total_loss = total_loss / self.accumulation_steps

                if is_train:
                    if self.device.type == 'cuda':
                        self.scaler.scale(total_loss).backward()
                    else:
                        total_loss.backward()

                    if (i + 1) % self.accumulation_steps == 0 or (i + 1) == len(loader):
                        if self.device.type == 'cuda':
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            self.optimizer.step()
                        self.optimizer.zero_grad()

                # Metrics
                preds = logits_student.argmax(dim=1)
                acc = (preds.eq(target).sum().item() / target.size(0)) * 100.0
                
                # Batch UAR (approximate)
                batch_cm = confusion_matrix(target.cpu().numpy(), preds.cpu().numpy(), labels=list(range(logits_student.size(1))))
                batch_class_acc = batch_cm.diagonal() / (batch_cm.sum(axis=1) + 1e-6)
                batch_uar = np.nanmean(batch_class_acc) * 100.0

                losses.update(total_loss.item() * self.accumulation_steps, target.size(0))
                kl_losses.update(kl_loss.item() if hasattr(kl_loss, 'item') else 0.0, target.size(0))
                war_meter.update(acc, target.size(0))
                uar_meter.update(batch_uar, target.size(0))

                all_preds.append(preds.cpu())
                all_targets.append(target.cpu())

                if i % self.print_freq == 0:
                    progress.display(i)
        
        # Calculate Epoch Metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        
        cm = confusion_matrix(all_targets.numpy(), all_preds.numpy())
        war = war_meter.avg # Weighted Average Recall (WAR) is the overall accuracy
        
        # Unweighted Average Recall (UAR)
        class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-6)
        uar = np.nanmean(class_acc) * 100

        # Log metrics to file like parent class does
        summary = f'{prefix} * WAR: {war:.3f} | UAR: {uar:.3f}'
        print(summary)
        with open(self.log_txt_path, 'a') as f:
            f.write(summary + '\n')

        return war, uar, losses.avg, cm
