# losses/clip_perceptual.py
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Normalize, Resize, Compose

class CLIPPerceptualLoss(nn.Module):
    """
    CLIP-based Perceptual Loss (CLIP-SRGAN)
    
    Extracts features from intermediate layers of a CLIP ViT-B-32 model.
    """
    def __init__(self, device, model_name='ViT-B-32', pretrained='laion2b_s34b_b79k', layers_to_use=[3, 6, 9], distance='l1'):
        super().__init__()
        self.device = device
        self.distance = distance
        
        # Load the CLIP model (ViT-B-32)
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.visual.to(device).eval()
        
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.layers_to_use = layers_to_use
        self.feature_hooks = []
        
        # Register forward hooks to capture intermediate layer outputs
        for i, block in enumerate(self.model.transformer.resblocks):
            if i in self.layers_to_use:
                block.register_forward_hook(self._create_hook())
        
        # CLIP Input Preprocessing
        self.preprocess = Compose([
            Resize((224, 224), interpolation=Resize.Interpolation.BICUBIC, antialias=True),
            Normalize(mean=(0.48145466, 0.4578275, 0.40821073), 
                        std=(0.26862954, 0.26130258, 0.27577711)),
        ])

    def _create_hook(self):
        """Creates a hook function to append features to self.feature_hooks."""
        def hook(model, input, output):
            self.feature_hooks.append(output)
        return hook

    def _get_features(self, x):
        """Clears hooks, runs model, and returns captured features."""
        self.feature_hooks = []
        _ = self.model(self.preprocess(x))
        return self.feature_hooks

    def forward(self, sr_image, hr_image):
        """
        Calculates the L1 or Cosine loss between intermediate CLIP features.
        """
        sr_features = self._get_features(sr_image)
        hr_features = self._get_features(hr_image)
        
        total_loss = 0.0
        for sr_feat, hr_feat in zip(sr_features, hr_features):
            if self.distance == 'l1':
                total_loss += F.l1_loss(sr_feat, hr_feat)
            elif self.distance == 'cos':
                total_loss += (1 - F.cosine_similarity(sr_feat, hr_feat, dim=-1)).mean()
                
        return total_loss / len(self.layers_to_use)