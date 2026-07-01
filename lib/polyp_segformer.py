
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.segformer import SegFormerBackbone
from lib.pvt import BasicConv2d, CFM, ChannelAttention, SpatialAttention, AdvancedGuidanceModule
from lib.gastronet_adapter import UNetDecoderAdapter
from lib.gastronet_processor import GastroNetProcessor

class PolypSegFormer(nn.Module):
    def __init__(self, channel=32, model_name="nvidia/mit-b0", 
                 use_gastronet=True, gastronet_weights=None, freeze_gastronet=False, 
                 gastronet_mode='last_only'):
        super(PolypSegFormer, self).__init__()

        # Initialize SegFormer Backbone
        self.backbone = SegFormerBackbone(model_name=model_name, pretrained=True, in_chans=4)
        
        # Get embedding dimensions from the backbone
        self.embed_dims = self.backbone.embed_dims
        self.channels = channel

        # Translayers (Adapting feature maps to common channel size)
        self.Translayer2_0 = BasicConv2d(self.embed_dims[0], channel, 1)
        self.Translayer2_1 = BasicConv2d(self.embed_dims[1], channel, 1)
        self.Translayer3_1 = BasicConv2d(self.embed_dims[2], channel, 1)
        self.Translayer4_1 = BasicConv2d(self.embed_dims[3], channel, 1)

        # Core modules (Same as PolypPVT)
        self.CFM = CFM(channel)
        self.ca = ChannelAttention(self.embed_dims[0])
        self.sa = SpatialAttention()
        self.SAM_feature_agg = nn.Conv2d(channel, channel, 1)

        # Prediction heads
        self.down05 = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
        self.out_SAM = nn.Conv2d(channel, 1, 1)
        self.out_CFM = nn.Conv2d(channel, 1, 1)

        # Advanced Guidance Module
        guidance_embed_dim = 256
        self.guidance_module = AdvancedGuidanceModule(ph_out_dim=guidance_embed_dim)
        
        # GastroNet Sequential Processing Components
        self.use_gastronet = use_gastronet
        self.gastronet_mode = gastronet_mode if use_gastronet else None
        
        if self.use_gastronet:
            print(f"Initializing GastroNet sequential processing (mode: {gastronet_mode})...")
            # U-Net decoder adapter: SegFormer stages -> pseudo-RGB
            self.gastronet_adapter = UNetDecoderAdapter()
            
            # GastroNet processor: pseudo-RGB -> refined features
            # Output will be at natural ViT patch grid size (24x24 for 336x336 input)
            # Then resized dynamically in forward pass to match original stage sizes
            self.gastronet_processor = GastroNetProcessor(
                weights_path=gastronet_weights,
                output_channels=self.embed_dims[3],  # Match stage 4 channels (256)
                output_size=None,  # Let it output at natural 24x24 patch size
                freeze_backbone=freeze_gastronet,
                output_mode=gastronet_mode,
                stage_channels=self.embed_dims  # [32, 64, 160, 256]
            )
            print(f"GastroNet components initialized ({gastronet_mode} mode).")

    def forward(self, x=None, features=None, sam_mask=None, depth=None):
        """Forward pass.
        Accept either an input tensor `x` (will run backbone internally) or precomputed
        `features` (tuple/list of 4 feature maps from the SegFormer backbone). This
        allows the training loop to call the backbone once and pass features to the
        model to avoid duplicated backbone computation.
        """
        # If features are not provided, compute them with the backbone
        if features is None:
            if x is None:
                raise ValueError("Either input tensor `x` or precomputed `features` must be provided.")
            # Concatenate depth if provided
            if depth is not None:
                x = torch.cat([x, depth], dim=1)
            elif x.shape[1] == 3:
                # If no depth, add dummy zero depth
                dummy_depth = torch.zeros_like(x[:, 0:1, :, :])
                x = torch.cat([x, dummy_depth], dim=1)
            features = self.backbone(x)

        # SegFormer returns a list/tuple of features (4 stages expected)
        # Handle both 4-element and 5-element feature lists (5th is patch embeddings)
        if len(features) == 5:
            x1, x2, x3, x4 = features[1], features[2], features[3], features[4]
        else:
            x1, x2, x3, x4 = features[0], features[1], features[2], features[3]
        
        # GastroNet sequential processing: refine features based on mode
        if self.use_gastronet:
            # Pass all 4 stages through U-Net adapter
            pseudo_rgb = self.gastronet_adapter([x1, x2, x3, x4])  # [B, 3, 336, 336]
            
            # Process through GastroNet ViT based on output mode
            if self.gastronet_mode == 'all_stages':
                # Refine all 4 stages
                x1, x2, x3, x4 = self.gastronet_processor(pseudo_rgb, [x1, x2, x3, x4])
                
            elif self.gastronet_mode == 'first_last':
                # Refine only stage1 and stage4
                x1_refined, x4_refined = self.gastronet_processor(pseudo_rgb, [x1, x4])
                x1 = x1_refined
                x4 = x4_refined
                # x2 and x3 remain unchanged
                
            else:  # 'last_only' (default)
                # Store original x4 spatial dimensions for later matching
                original_x4_size = x4.shape[2:]  # (H, W)
                
                # Refine only stage4
                x4_refined = self.gastronet_processor(pseudo_rgb)  # [B, 256, 24, 24]
                
                # Resize refined features to match original x4 spatial dimensions
                # This is crucial for multi-scale training where x4 size varies
                if x4_refined.shape[2:] != original_x4_size:
                    x4_refined = F.interpolate(
                        x4_refined, 
                        size=original_x4_size, 
                        mode='bilinear', 
                        align_corners=False
                    )
                
                # Replace original stage 4 with refined features
                x4 = x4_refined

        # CIM and CFM logic
        x1 = self.ca(x1) * x1
        cim_feature = self.sa(x1) * x1
        
        x2_t = self.Translayer2_1(x2)
        x3_t = self.Translayer3_1(x3)
        x4_t = self.Translayer4_1(x4)
        
        cfm_feature = self.CFM(x4_t, x3_t, x2_t)

        # SAM logic
        T2 = self.Translayer2_0(cim_feature)
        T2 = self.down05(T2)
        sam_feature = self.SAM_feature_agg(cfm_feature + T2)

        # Predictions
        prediction1 = self.out_CFM(cfm_feature)
        prediction2 = self.out_SAM(sam_feature)
        
        prediction1_8 = F.interpolate(prediction1, scale_factor=8, mode='bilinear')
        prediction2_8 = F.interpolate(prediction2, scale_factor=8, mode='bilinear')

        # Topological Guidance
        z_seg, z_sam = None, None
        if sam_mask is not None:
            sam_mask_resized = F.interpolate(sam_mask, size=prediction2_8.shape[2:], mode='bilinear',
                                             align_corners=False)
            pred_mask = torch.sigmoid(prediction2_8)

            z_sam = self.guidance_module(sam_mask_resized.detach())
            z_seg = self.guidance_module(pred_mask)
            z_sam = z_sam.detach()

        return prediction1_8, prediction2_8, z_seg, z_sam
