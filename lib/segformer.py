import torch
import torch.nn as nn
from transformers import SegformerModel, SegformerConfig

class SegFormerBackbone(nn.Module):
    def __init__(self, model_name="nvidia/mit-b0", pretrained=True, in_chans=3):
        super().__init__()
        # Load the SegFormer model from Hugging Face
        # We only need the encoder (backbone) part usually for segmentation tasks
        if pretrained:
            # Load pretrained model first
            self.model = SegformerModel.from_pretrained(model_name)
            self.config = self.model.config
            
            # Adapt the input channels if needed
            if in_chans != 3:
                # Access the first patch embedding layer
                patch_embed = self.model.encoder.patch_embeddings[0].proj
                if patch_embed.in_channels == 3 and in_chans == 4:
                    # Expand the first convolutional layer to accept 4 channels
                    old_weight = patch_embed.weight.data  # Shape: [32, 3, 7, 7]
                    # Initialize new channel with zeros (or copy from one of RGB channels)
                    depth_weight = torch.zeros(old_weight.shape[0], 1, old_weight.shape[2], old_weight.shape[3], 
                                              dtype=old_weight.dtype, device=old_weight.device)
                    new_weight = torch.cat([old_weight, depth_weight], dim=1)  # Shape: [32, 4, 7, 7]
                    
                    # Create a new Conv2d layer with 4 input channels
                    new_proj = nn.Conv2d(in_chans, patch_embed.out_channels, 
                                        kernel_size=patch_embed.kernel_size,
                                        stride=patch_embed.stride, 
                                        padding=patch_embed.padding)
                    new_proj.weight.data = new_weight
                    if patch_embed.bias is not None:
                        new_proj.bias.data = patch_embed.bias.data
                    
                    # Replace the projection layer
                    self.model.encoder.patch_embeddings[0].proj = new_proj
                    
                # Update config
                self.config.num_channels = in_chans
        else:
            # Create model from config
            self.config = SegformerConfig.from_pretrained(model_name)
            self.config.num_channels = in_chans
            self.model = SegformerModel(self.config)
            
        # Expose embedding dimensions for downstream compatibility
        # mit-b0: [32, 64, 160, 256]
        self.embed_dims = self.config.hidden_sizes
            
    def forward(self, x):
        # SegformerModel outputs: last_hidden_state, hidden_states (tuple)
        # hidden_states contains outputs from each stage.
        
        outputs = self.model(x, output_hidden_states=True)
        
        # outputs.hidden_states is a tuple of the outputs of the embeddings + each layer
        # For Segformer, hidden_states typically contains 4 feature maps from the 4 stages.
        # Let's inspect the length during runtime if needed, but per docs it should supply the features.
        
        features = outputs.hidden_states
        
        # We want to ensure we return the features expected by a decoder.
        # Usually these are the outputs of the 4 Transformer blocks.
        
        return features

if __name__ == "__main__":
    # Simple test
    model = SegFormerBackbone()
    dummy_input = torch.randn(1, 3, 224, 224)
    outs = model(dummy_input)
    print(f"Number of feature maps: {len(outs)}")
    for i, f in enumerate(outs):
        print(f"Feature {i} shape: {f.shape}")
