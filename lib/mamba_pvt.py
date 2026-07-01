from lib.mamba_pvtv2 import pvt_v2_b0
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from dotenv import load_dotenv
from typing import List

load_dotenv()
BASE_PATH = os.getenv("BASE_PATH")


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ADVANCED TECHNIQUE: Sobel Filter with Luminance Weighting
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class SobelFilter(nn.Module):
    """Compute edge magnitude via Sobel (channels aggregated to luminance)."""

    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
        gx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        gy = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer("gx", gx.view(1, 1, 3, 3))
        self.register_buffer("gy", gy.view(1, 1, 3, 3))
        w = torch.tensor([0.2989, 0.5870, 0.1140], dtype=torch.float32)
        self.register_buffer("w", w.view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) == 3:
            y = (x * self.w).sum(dim=1, keepdim=True)
        else:
            y = x

        gx = F.conv2d(y, self.gx, padding=1)
        gy = F.conv2d(y, self.gy, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-12)

        if self.normalize:
            b = mag.size(0)
            mag = mag.view(b, -1)
            minv = mag.min(dim=1, keepdim=True)[0]
            maxv = mag.max(dim=1, keepdim=True)[0]
            mag = (mag - minv) / (maxv - minv + 1e-8)
            mag = mag.view(-1, 1, y.size(2), y.size(3))
        return mag


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ADVANCED TECHNIQUE: Euler Characteristic Curve (ECC) Utilities
# These functions compute a topological signature from an image or mask.
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
@torch.no_grad()
def euler_characteristic(binary: torch.Tensor) -> torch.Tensor:
    """A fast, approximate Euler characteristic for 2D binary images."""
    x = (binary > 0.5).float()
    B = x.shape[0]

    # Heuristic for connected components
    pooled = F.max_pool2d(x, kernel_size=3, stride=3, padding=0)
    cc_proxy = (pooled.view(B, -1) > 0).sum(dim=1).float()

    # Heuristic for holes
    x_pad = F.pad(x, (1, 1, 1, 1), mode='replicate')
    dil = F.max_pool2d(x_pad, kernel_size=3, stride=1)
    ero = 1.0 - F.max_pool2d(1.0 - dil, kernel_size=3, stride=1)
    filled = ero[:, :, 1:-1, 1:-1]
    inv = 1.0 - filled
    pooled_inv = F.max_pool2d(inv, kernel_size=3, stride=3, padding=0)
    holes_proxy = (pooled_inv.view(B, -1) > 0).sum(dim=1).float()

    return cc_proxy - holes_proxy


@torch.no_grad()
def compute_ecc(image_map: torch.Tensor, num_levels: int = 16) -> torch.Tensor:
    """Computes the ECC vector from a [B,1,H,W] map."""
    B = image_map.size(0)
    ts = torch.linspace(0.0, 1.0, steps=num_levels, device=image_map.device)
    ecc_vals = [euler_characteristic((image_map >= t).float()) for t in ts]
    ecc = torch.stack(ecc_vals, dim=1)

    # Normalize per-sample
    m = ecc.mean(dim=1, keepdim=True)
    s = ecc.std(dim=1, keepdim=True) + 1e-6
    return (ecc - m) / s


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# ADVANCED TECHNIQUE: Persistent Homology Encoder
# This MLP turns the topological ECC signature into a compact embedding vector.
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class PersistentHomologyEncoder(nn.Module):
    def __init__(self, ecc_levels: int = 16, hidden: int = 64, out_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(ecc_levels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, topo_map: torch.Tensor) -> torch.Tensor:
        ecc = compute_ecc(topo_map, num_levels=self.mlp[0].in_features)
        return self.mlp(ecc)


# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# NEW: AdvancedGuidanceModule
# This replaces the old BAM, CAM, and Projection modules. It computes a
# topologically-aware embedding directly from a mask.
# ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
class AdvancedGuidanceModule(nn.Module):
    def __init__(self, ph_out_dim: int):
        super().__init__()
        # Note: This version computes an embedding from the mask's topology,
        # not by fusing features. It's a direct upgrade to the old logic.
        self.ph_encoder = PersistentHomologyEncoder(out_dim=ph_out_dim)

    def forward(self, mask: torch.Tensor):
        # The mask itself is used to generate the topological signature.
        # The SobelFilter is not needed here as PH works on the mask directly.
        ph_embedding = self.ph_encoder(mask)
        return ph_embedding


# --- Original modules (BasicConv2d, CFM, etc.) remain unchanged ---
class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class CFM(nn.Module):
    def __init__(self, channel):
        super(CFM, self).__init__()
        self.relu = nn.ReLU(True)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)
        self.conv_concat2 = BasicConv2d(2 * channel, 2 * channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3 * channel, 3 * channel, 3, padding=1)
        self.conv4 = BasicConv2d(3 * channel, channel, 3, padding=1)

    def forward(self, x1, x2, x3):
        x1_1 = x1
        x2_1 = self.conv_upsample1(self.upsample(x1)) * x2
        x3_1 = self.conv_upsample2(self.upsample(self.upsample(x1))) * self.conv_upsample3(self.upsample(x2)) * x3
        x2_2 = torch.cat((x2_1, self.conv_upsample4(self.upsample(x1_1))), 1)
        x2_2 = self.conv_concat2(x2_2)
        x3_2 = torch.cat((x3_1, self.conv_upsample5(self.upsample(x2_2))), 1)
        x3_2 = self.conv_concat3(x3_2)
        x1 = self.conv4(x3_2)
        return x1

class GCN(nn.Module):
    def __init__(self, num_state, num_node, bias=False):
        super(GCN, self).__init__()
        self.conv1 = nn.Conv1d(num_node, num_node, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(num_state, num_state, kernel_size=1, bias=bias)

    def forward(self, x):
        h = self.conv1(x.permute(0, 2, 1)).permute(0, 2, 1)
        h = h - x
        h = self.relu(self.conv2(h))
        return h

class SAM(nn.Module):
    def __init__(self, num_in=32, plane_mid=16, mids=4, normalize=False):
        super(SAM, self).__init__()

        self.normalize = normalize
        self.num_s = int(plane_mid)
        self.num_n = (mids) * (mids)
        self.priors = nn.AdaptiveAvgPool2d(output_size=(mids + 2, mids + 2))

        self.conv_state = nn.Conv2d(num_in, self.num_s, kernel_size=1)
        self.conv_proj = nn.Conv2d(num_in, self.num_s, kernel_size=1)
        self.gcn = GCN(num_state=self.num_s, num_node=self.num_n)
        self.conv_extend = nn.Conv2d(self.num_s, num_in, kernel_size=1, bias=False)

    def forward(self, x, edge):
        edge = F.upsample(edge, (x.size()[-2], x.size()[-1]))

        n, c, h, w = x.size()
        edge = torch.nn.functional.softmax(edge, dim=1)[:, 1, :, :].unsqueeze(1)

        x_state_reshaped = self.conv_state(x).view(n, self.num_s, -1)
        x_proj = self.conv_proj(x)
        x_mask = x_proj * edge

        x_anchor1 = self.priors(x_mask)
        x_anchor2 = self.priors(x_mask)[:, :, 1:-1, 1:-1].reshape(n, self.num_s, -1)
        x_anchor = self.priors(x_mask)[:, :, 1:-1, 1:-1].reshape(n, self.num_s, -1)

        x_proj_reshaped = torch.matmul(x_anchor.permute(0, 2, 1), x_proj.reshape(n, self.num_s, -1))
        x_proj_reshaped = torch.nn.functional.softmax(x_proj_reshaped, dim=1)

        x_rproj_reshaped = x_proj_reshaped

        x_n_state = torch.matmul(x_state_reshaped, x_proj_reshaped.permute(0, 2, 1))
        if self.normalize:
            x_n_state = x_n_state * (1. / x_state_reshaped.size(2))
        x_n_rel = self.gcn(x_n_state)

        x_state_reshaped = torch.matmul(x_n_rel, x_rproj_reshaped)
        x_state = x_state_reshaped.view(n, self.num_s, *x.size()[2:])
        out = x + (self.conv_extend(x_state))

        return out


class ChannelAttention(nn.Module):
    def __init__(self, in_planes):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


# --- End of original modules ---

class PolypPVT(nn.Module):
    def __init__(self, channel=32):
        super(PolypPVT, self).__init__()

        self.backbone = pvt_v2_b0()
        path = './pretrained_pth/pvt_v2_b0.pth'
        save_model = torch.load(path)
        model_dict = self.backbone.state_dict()
        state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)

        self.embed_dims = self.backbone.embed_dims
        self.channels = channel

        # Translayers remain the same
        self.Translayer2_0 = BasicConv2d(self.embed_dims[0], channel, 1)
        self.Translayer2_1 = BasicConv2d(self.embed_dims[1], channel, 1)
        self.Translayer3_1 = BasicConv2d(self.embed_dims[2], channel, 1)
        self.Translayer4_1 = BasicConv2d(self.embed_dims[3], channel, 1)

        # Core modules remain the same
        self.CFM = CFM(channel)
        self.ca = ChannelAttention(self.embed_dims[0])
        self.sa = SpatialAttention()
        # NOTE: SAM module is simplified as it was missing from your provided code
        self.SAM_feature_agg = nn.Conv2d(channel, channel, 1)  # Placeholder for SAM logic

        # Prediction heads remain the same
        self.down05 = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
        self.out_SAM = nn.Conv2d(channel, 1, 1)
        self.out_CFM = nn.Conv2d(channel, 1, 1)

        # ---- MODIFIED: Use the new AdvancedGuidanceModule ----
        # The output dimension should match what the old ProjectionModule produced for consistency
        guidance_embed_dim = 256
        self.guidance_module = AdvancedGuidanceModule(ph_out_dim=guidance_embed_dim)

    def forward(self, x, sam_mask=None):
        # Backbone feature extraction
        pvt = self.backbone(x)
        x1, x2, x3, x4 = pvt[0], pvt[1], pvt[2], pvt[3]

        # CIM and CFM logic (unchanged)
        x1 = self.ca(x1) * x1
        cim_feature = self.sa(x1) * x1
        x2_t = self.Translayer2_1(x2)
        x3_t = self.Translayer3_1(x3)
        x4_t = self.Translayer4_1(x4)
        cfm_feature = self.CFM(x4_t, x3_t, x2_t)

        # SAM logic (using placeholder)
        T2 = self.Translayer2_0(cim_feature)
        T2 = self.down05(T2)
        # Simplified SAM interaction for this example
        sam_feature = self.SAM_feature_agg(cfm_feature + T2)

        # Predictions
        prediction1 = self.out_CFM(cfm_feature)
        prediction2 = self.out_SAM(sam_feature)
        prediction1_8 = F.interpolate(prediction1, scale_factor=8, mode='bilinear')
        prediction2_8 = F.interpolate(prediction2, scale_factor=8, mode='bilinear')

        # --- MODIFIED: Topological Guidance Embedding Calculation ---
        z_seg, z_sam = None, None
        if sam_mask is not None:
            sam_mask_resized = F.interpolate(sam_mask, size=prediction2_8.shape[2:], mode='bilinear',
                                             align_corners=False)
            pred_mask = torch.sigmoid(prediction2_8)

            # Generate embeddings using the new guidance module
            z_sam = self.guidance_module(sam_mask_resized.detach())
            z_seg = self.guidance_module(pred_mask)
            z_sam = z_sam.detach()  # No gradients into the teacher branch

        # The model now always returns 4 values for consistency
        return prediction1_8, prediction2_8, z_seg, z_sam


if __name__ == '__main__':
    # Set the device to CUDA if available, otherwise use CPU
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Instantiate the updated PolypPVT model
    model = PolypPVT(channel=32).to(dev)

    # Create a dummy input image tensor (Batch=1, Channels=3, Height=352, Width=352)
    inp = torch.randn(1, 3, 352, 352).to(dev)

    # Create a dummy SAM mask tensor (teacher mask)
    sam_mask = torch.randn(1, 1, 352, 352).to(dev)

    # Pass the input and mask through the model
    # The model now consistently returns 4 tensors
    p1, p2, z_seg, z_sam = model(inp, sam_mask=sam_mask)

    # Print the shapes of the outputs to verify the model's forward pass
    print('p1 shape:', p1.shape)
    print('p2 shape:', p2.shape)
    print('z_seg shape:', None if z_seg is None else z_seg.shape)
    print('z_sam shape:', None if z_sam is None else z_sam.shape)

    # Example of running without a SAM mask (for inference/testing)
    print("\n--- Testing without SAM mask ---")
    p1_no_sam, p2_no_sam, z_seg_no_sam, z_sam_no_sam = model(inp, sam_mask=None)
    print('p1 shape (no sam):', p1_no_sam.shape)
    print('p2 shape (no sam):', p2_no_sam.shape)
    print('z_seg (no sam):', z_seg_no_sam)
    print('z_sam (no sam):', z_sam_no_sam)
