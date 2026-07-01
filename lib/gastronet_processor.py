import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import warnings


class GastroNetProcessor(nn.Module):
    """
    Wrapper for GastroNetDinov2 (ViT-Base) that processes pseudo-RGB features
    and projects them back to segmentation-friendly format.
    
    Input: [B, 3, 336, 336] pseudo-RGB from adapter
    Output: [B, 256, H, W] refined features for segmentation
    """
    
    def __init__(self, weights_path=None, output_channels=256, output_size=None, freeze_backbone=False,
                 output_mode='last_only', stage_channels=[32, 64, 160, 256]):
        """
        Args:
            weights_path: Path to GastroNet pretrained weights
            output_channels: Output channels for single-stage mode (used with output_mode='last_only')
            output_size: Target spatial size (if None, outputs at natural 24x24)
            freeze_backbone: Whether to freeze ViT parameters
            output_mode: One of ['last_only', 'all_stages', 'first_last']
                - 'last_only': Refine only stage4 (default, lightweight)
                - 'all_stages': Refine all 4 stages (maximum refinement)
                - 'first_last': Refine stage1 and stage4 (balanced)
            stage_channels: Channel dimensions for all 4 stages [32, 64, 160, 256]
        """
        super().__init__()
        
        self.output_mode = output_mode
        self.output_size = output_size
        self.stage_channels = stage_channels
        
        # For backward compatibility
        if output_mode == 'last_only':
            self.output_channels = output_channels
        else:
            self.output_channels = None
        
        try:
            import timm
        except ImportError:
            raise ImportError("timm library is required. Install with: pip install timm")
        
        # Load ViT-Base with DINOv2 architecture
        print("Loading GastroNet ViT-Base model...")
        self.vit = timm.create_model(
            "timm/vit_base_patch14_dinov2.lvd142m",
            pretrained=False,  # We'll load custom weights
            num_classes=0,  # No classification head, just features
            img_size=336,
        )
        
        # Load GastroNet pretrained weights if provided
        if weights_path is not None and os.path.exists(weights_path):
            print(f"Loading GastroNet weights from: {weights_path}")
            try:
                state = torch.load(weights_path, map_location='cpu')
                # The checkpoint contains 'teacher' key according to the documentation
                if 'teacher' in state:
                    state_dict = state['teacher']
                else:
                    state_dict = state
                
                # Remove 'backbone.' prefix if present
                clean_state = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
                
                # Load weights (strict=False to allow for any missing keys)
                msg = self.vit.load_state_dict(clean_state, strict=False)
                print(f"Loaded weights: {msg}")
            except Exception as e:
                warnings.warn(f"Failed to load GastroNet weights: {e}. Using random initialization.")
        else:
            if weights_path is not None:
                warnings.warn(f"Weights not found at {weights_path}. Using random initialization.")
        
        # Freeze backbone if requested
        if freeze_backbone:
            print("Freezing GastroNet ViT backbone...")
            for param in self.vit.parameters():
                param.requires_grad = False
        
        # Get ViT embedding dimension
        # For ViT-Base, this is 768
        vit_embed_dim = self.vit.embed_dim  # 768
        
        # Create projection heads based on output mode
        if self.output_mode == 'all_stages':
            # Create 4 separate projection heads for all stages
            print(f"Creating projection heads for all 4 stages: {self.stage_channels}")
            self.projections = nn.ModuleList([
                self._make_projection(vit_embed_dim, ch) 
                for ch in self.stage_channels
            ])
            self.stage_output_sizes = [(88, 88), (44, 44), (22, 22), (11, 11)]  # Natural sizes for 352 input
            
        elif self.output_mode == 'first_last':
            # Create 2 projection heads for stage1 and stage4
            print(f"Creating projection heads for stages 1 and 4: [{self.stage_channels[0]}, {self.stage_channels[3]}]")
            self.projections = nn.ModuleDict({
                'stage1': self._make_projection(vit_embed_dim, self.stage_channels[0]),
                'stage4': self._make_projection(vit_embed_dim, self.stage_channels[3])
            })
            self.stage_output_sizes = {
                'stage1': (88, 88),
                'stage4': (11, 11)
            }
            
        else:  # 'last_only' (default, backward compatible)
            # Single projection head for stage4 only
            print(f"Creating projection head for stage 4: {output_channels} channels")
            self.projection = self._make_projection(vit_embed_dim, output_channels)
    
    def _make_projection(self, in_dim, out_dim):
        """Helper to create a projection head"""
        return nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_dim)
        )
        
    def forward(self, pseudo_rgb, original_stages=None):
        """
        Args:
            pseudo_rgb: [B, 3, 336, 336] pseudo-RGB features from adapter
            original_stages: Original stage features for size matching
                - For 'last_only': single tensor or None
                - For 'first_last': list [stage1, stage4]
                - For 'all_stages': list [stage1, stage2, stage3, stage4]
        
        Returns:
            Refined features based on output_mode:
                - 'last_only': single tensor [B, 256, H, W]
                - 'first_last': tuple (stage1_refined, stage4_refined)
                - 'all_stages': tuple (stage1_refined, stage2_refined, stage3_refined, stage4_refined)
        """
        B = pseudo_rgb.shape[0]
        
        # Process through ViT
        vit_features = self.vit.forward_features(pseudo_rgb)  # [B, num_patches+1, 768]
        
        # Remove CLS token (first token)
        patch_tokens = vit_features[:, 1:, :]  # [B, 576, 768] for 24x24 patches
        
        # Calculate patch grid size
        num_patches = patch_tokens.shape[1]
        patch_h = patch_w = int(num_patches ** 0.5)  # 24
        
        # Handle different output modes
        if self.output_mode == 'all_stages':
            # Project to all 4 stages
            refined_stages = []
            for i, projection in enumerate(self.projections):
                # Project and reshape
                projected = projection(patch_tokens)  # [B, 576, ch_i]
                refined = projected.transpose(1, 2).reshape(B, self.stage_channels[i], patch_h, patch_w)
                
                # Resize to match original stage size
                if original_stages is not None:
                    target_size = original_stages[i].shape[2:]
                else:
                    target_size = self.stage_output_sizes[i]
                
                if refined.shape[2:] != target_size:
                    refined = F.interpolate(refined, size=target_size, mode='bilinear', align_corners=False)
                
                refined_stages.append(refined)
            
            return tuple(refined_stages)  # (stage1, stage2, stage3, stage4)
        
        elif self.output_mode == 'first_last':
            # Project to stage1 and stage4
            refined_stages = {}
            for idx, stage_name in enumerate(['stage1', 'stage4']):
                projection = self.projections[stage_name]
                stage_idx = 0 if stage_name == 'stage1' else 3
                
                # Project and reshape
                projected = projection(patch_tokens)  # [B, 576, ch]
                refined = projected.transpose(1, 2).reshape(B, self.stage_channels[stage_idx], patch_h, patch_w)
                
                # Resize to match original stage size
                if original_stages is not None:
                    # original_stages is [stage1, stage4], so use idx (0, 1) not stage_idx (0, 3)
                    target_size = original_stages[idx].shape[2:]
                else:
                    target_size = self.stage_output_sizes[stage_name]
                
                if refined.shape[2:] != target_size:
                    refined = F.interpolate(refined, size=target_size, mode='bilinear', align_corners=False)
                
                refined_stages[stage_name] = refined
            
            return refined_stages['stage1'], refined_stages['stage4']
        
        else:  # 'last_only' (default, backward compatible)
            # Project to stage4 only
            projected = self.projection(patch_tokens)  # [B, 576, output_channels]
            
            # Reshape to spatial format
            refined_features = projected.transpose(1, 2).reshape(B, self.output_channels, patch_h, patch_w)
            # [B, output_channels, 24, 24]
            
            # Resize to desired output size if specified and different
            if self.output_size is not None and (patch_h, patch_w) != self.output_size:
                refined_features = F.interpolate(
                    refined_features, 
                    size=self.output_size, 
                    mode='bilinear', 
                    align_corners=False
                )
            
            return refined_features


if __name__ == "__main__":
    # Test the processor
    print("Testing GastroNetProcessor...")
    
    # Test without weights (random initialization)
    processor = GastroNetProcessor(
        weights_path=None,  # Will use random initialization
        output_channels=256,
        output_size=(11, 11)
    )
    
    # Create dummy pseudo-RGB input
    batch_size = 2
    dummy_input = torch.randn(batch_size, 3, 336, 336)
    
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Test forward pass
    with torch.no_grad():
        output = processor(dummy_input)
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    assert output.shape == (batch_size, 256, 11, 11), "Output shape mismatch!"
    print("\n✓ GastroNetProcessor test passed!")
    
    # Test with different output size
    print("\nTesting with different output size...")
    processor2 = GastroNetProcessor(output_channels=256, output_size=(22, 22))
    with torch.no_grad():
        output2 = processor2(dummy_input)
    print(f"Output shape: {output2.shape}")
    assert output2.shape == (batch_size, 256, 22, 22), "Output shape mismatch!"
    print("✓ Flexible output size test passed!")
