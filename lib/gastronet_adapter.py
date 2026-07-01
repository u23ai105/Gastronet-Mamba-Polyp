import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderBlock(nn.Module):
    """U-Net decoder block with skip connection."""
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x, skip):
        """
        Args:
            x: upsampled features from previous layer
            skip: skip connection features from encoder
        """
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Double convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x


class UNetDecoderAdapter(nn.Module):
    """
    U-Net style decoder that converts SegFormer multi-stage features to 
    a pseudo-RGB image suitable for GastroNet ViT input.
    
    Input: SegFormer features from all 4 stages
        - Stage 1: [B, 32, 88, 88]   (stride 4)
        - Stage 2: [B, 64, 44, 44]   (stride 8)
        - Stage 3: [B, 160, 22, 22]  (stride 16)
        - Stage 4: [B, 256, 11, 11]  (stride 32)
    
    Output: [B, 3, 336, 336] pseudo-RGB image for GastroNet
    """
    
    def __init__(self):
        super().__init__()
        
        # Decoder blocks with progressive upsampling
        # Each block: upsample → concat skip → conv
        
        # Decoder Block 1: 256 (stage4) + 160 (stage3) -> 128
        self.decoder1 = DecoderBlock(in_channels=256, skip_channels=160, out_channels=128)
        
        # Decoder Block 2: 128 + 64 (stage2) -> 64
        self.decoder2 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)
        
        # Decoder Block 3: 64 + 32 (stage1) -> 32
        self.decoder3 = DecoderBlock(in_channels=64, skip_channels=32, out_channels=32)
        
        # Final projection to 3-channel pseudo-RGB
        # Upsample from 88x88 to 336x336 is a factor of ~3.82
        # We'll use interpolation for this large upsampling
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),  # 1x1 conv to get 3 channels
            nn.Tanh()  # Normalize to [-1, 1] range
        )
        
    def forward(self, features):
        """
        Args:
            features: tuple/list of SegFormer features (stage1, stage2, stage3, stage4)
        
        Returns:
            pseudo_rgb: [B, 3, 336, 336] tensor
        """
        # Unpack features
        # Note: SegFormer returns features with an extra element at index 0
        # which is the patch embeddings. We use indices 1-4 for stages 1-4
        if len(features) == 5:
            # If there are 5 elements, skip the first one (patch embeddings)
            stage1, stage2, stage3, stage4 = features[1], features[2], features[3], features[4]
        else:
            # Otherwise assume exactly 4 stages
            stage1, stage2, stage3, stage4 = features[0], features[1], features[2], features[3]
        
        # Bottom: Start from stage 4
        x = stage4  # [B, 256, 11, 11]
        
        # Decoder Block 1: upsample and fuse with stage 3
        x = F.interpolate(x, size=stage3.shape[2:], mode='bilinear', align_corners=False)
        x = self.decoder1(x, stage3)  # [B, 128, 22, 22]
        
        # Decoder Block 2: upsample and fuse with stage 2
        x = F.interpolate(x, size=stage2.shape[2:], mode='bilinear', align_corners=False)
        x = self.decoder2(x, stage2)  # [B, 64, 44, 44]
        
        # Decoder Block 3: upsample and fuse with stage 1
        x = F.interpolate(x, size=stage1.shape[2:], mode='bilinear', align_corners=False)
        x = self.decoder3(x, stage1)  # [B, 32, 88, 88]
        
        # Final upsampling to 336x336
        x = F.interpolate(x, size=(336, 336), mode='bilinear', align_corners=False)
        
        # Project to 3 channels (pseudo-RGB)
        pseudo_rgb = self.final_conv(x)  # [B, 3, 336, 336]
        
        return pseudo_rgb


if __name__ == "__main__":
    # Test the adapter
    print("Testing UNetDecoderAdapter...")
    
    adapter = UNetDecoderAdapter()
    
    # Create dummy SegFormer features
    batch_size = 2
    dummy_features = [
        torch.randn(batch_size, 32, 88, 88),   # stage 1
        torch.randn(batch_size, 64, 44, 44),   # stage 2
        torch.randn(batch_size, 160, 22, 22),  # stage 3
        torch.randn(batch_size, 256, 11, 11),  # stage 4
    ]
    
    # Test forward pass
    with torch.no_grad():
        output = adapter(dummy_features)
    
    print(f"Input stages shapes:")
    for i, feat in enumerate(dummy_features):
        print(f"  Stage {i+1}: {feat.shape}")
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    assert output.shape == (batch_size, 3, 336, 336), "Output shape mismatch!"
    print("\n✓ UNetDecoderAdapter test passed!")
