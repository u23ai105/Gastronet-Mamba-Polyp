import torch
import torch.nn as nn
import timm


class SwinTransformerBackbone(nn.Module):
    def __init__(self, model_name='swin_tiny_patch4_window7_224', pretrained=True, in_chans=3):
        super().__init__()

        # Load Swin Transformer from timm
        # features_only=True: Returns a list of feature maps from different stages
        # out_indices=(0, 1, 2, 3): Ensures we get features from all 4 stages
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_chans,
            out_indices=(0, 1, 2, 3)
        )

        # Dynamically get the number of channels for each stage
        # e.g., Swin-Tiny usually outputs [96, 192, 384, 768]
        self.embed_dims = self.model.feature_info.channels()

    def forward(self, x):
        # Returns a list of tensors: [x1, x2, x3, x4]
        features = self.model(x)
        return features


if __name__ == '__main__':
    # Sanity check
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SwinTransformerBackbone(in_chans=4).to(dev)
    inp = torch.randn(1, 4, 224, 224).to(dev)
    feats = model(inp)
    for f in feats:
        print(f.shape)
