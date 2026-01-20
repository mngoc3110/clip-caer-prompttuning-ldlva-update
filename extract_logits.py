import argparse
import os
import sys
import torch
import numpy as np
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.builders import build_model, get_class_info, build_dataloaders

def get_logits(model, loader, device, is_ensemble=False):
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
            logits = output['logits'] # Should be [B, 5] after internal mean if ens
            
            all_logits.append(logits.cpu())
            all_targets.append(target.cpu())

    return torch.cat(all_logits), torch.cat(all_targets)

def main():
    parser = argparse.ArgumentParser(description='Extract Logits for Ensemble')

    # Output file
    parser.add_argument('--output-file', type=str, required=True, help='Path to save .npy file')
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    
    # Data
    parser.add_argument('--root-dir', type=str, default='', help='Root directory')
    parser.add_argument('--test-annotation', type=str, required=True, help='Path to annotation file')
    
    # Model config
    parser.add_argument('--clip-path', type=str, default='ViT-B/32', help='CLIP model path')
    parser.add_argument('--dataset', type=str, default='RAER', help='Dataset name')
    parser.add_argument('--num-segments', type=int, default=16)
    parser.add_argument('--duration', type=int, default=1)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--text-type', type=str, default='class_descriptor')
    
    # Flexible params
    parser.add_argument('--contexts-number', type=int, default=12)
    parser.add_argument('--class-token-position', type=str, default='end')
    parser.add_argument('--class-specific-contexts', type=str, default='True')
    parser.add_argument('--load_and_tune_prompt_learner', type=str, default='True')
    parser.add_argument('--temporal-layers', type=int, default=1)
    parser.add_argument('--data-percentage', type=float, default=1.0)
    parser.add_argument('--legacy-fusion', action='store_true', help='Use legacy concat fusion (1024->512)')
    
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
    try:
        model = build_model(args, input_text)
        
        if args.text_type == 'prompt_ensemble':
            print("=> Adjusting Prompt Learner for Ensemble (15 prompts)...")
            model.prompt_learner.ctx = torch.nn.Parameter(torch.empty(15, args.contexts_number, 512))
            model.prompt_learner.token_prefix = torch.nn.Parameter(torch.empty(15, 1, 512))
            model.prompt_learner.token_suffix = torch.nn.Parameter(torch.empty(15, 64, 512))
            model.prompt_learner.n_cls = 15 

        if args.legacy_fusion:
            print("=> Applying LEGACY FUSION (Concat 1024 -> 512)...")
            model.project_fc = torch.nn.Linear(1024, 512)
            
            def legacy_forward(self, image_face, image_body, return_dict: bool = True):
                # Vision
                n, t, c, h, w = image_face.shape
                face_feat = self.image_encoder(image_face.view(-1, c, h, w).type(self.dtype))
                face_feat = face_feat.view(n, t, -1)
                v_face = self.temporal_net(face_feat)

                body_feat = self.image_encoder(image_body.view(-1, c, h, w).type(self.dtype))
                body_feat = body_feat.view(n, t, -1)
                v_body = self.temporal_net_body(body_feat)

                # Fusion
                video_features = torch.cat([v_face, v_body], dim=-1)
                video_features = self.project_fc(video_features)
                video_features = video_features / (video_features.norm(dim=-1, keepdim=True) + 1e-6)

                # Text
                prompts = self.prompt_learner() # [15, L, 512]
                
                # Patch tokenized_prompts for ensemble
                tokenized = self.prompt_learner.tokenized_prompts
                if prompts.shape[0] == 15 and tokenized.shape[0] == 5:
                    tokenized = tokenized.repeat_interleave(3, dim=0)
                
                text_features = self.text_encoder(prompts, tokenized)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                scale = self.logit_scale.exp()
                logits = scale * video_features @ text_features.t() # [B, 15]
                
                # Merge 15 back to 5
                if logits.shape[1] == 15:
                    logits = logits.view(logits.shape[0], 5, 3).mean(dim=2)
                
                if return_dict: return {'logits': logits}
                return logits

            import types
            model.forward = types.MethodType(legacy_forward, model)
        # -------------------------------------------

        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        msg = model.load_state_dict(checkpoint['state_dict'], strict=False)
        print(f"Load status: {msg}")
        
    except Exception as e:
        print(f"\nError loading model: {e}")
        return

    model = model.to(device)
    
    print("\n=> Extracting Logits...")
    logits, targets = get_logits(model, loader, device)
    
    data = {'logits': logits.numpy(), 'targets': targets.numpy()}
    np.save(args.output_file, data)
    print(f"\nSaved logits to {args.output_file} | Shape: {logits.shape}")

if __name__ == '__main__':
    main()
