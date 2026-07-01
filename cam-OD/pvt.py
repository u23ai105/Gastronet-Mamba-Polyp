from pvtv2 import pvt_v2_b2
from pvtv2 import pvt_v2_b0
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from dotenv import load_dotenv
load_dotenv()


BASE_PATH = os.getenv("BASE_PATH")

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
        x3_1 = self.conv_upsample2(self.upsample(self.upsample(x1))) \
               * self.conv_upsample3(self.upsample(x2)) * x3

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
    def __init__(self, in_planes, ratio=16):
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

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class SobelEdgeDetector(nn.Module):
    """Differentiable Sobel-based edge detector.
       Input: (B,1,H,W) or (B,C,H,W) -> we compute on grayscale single channel.
       Output: (B,1,H,W) edges normalized to [0,1].
    """

    def __init__(self):
        super().__init__()
        # Sobel kernels (horizontal, vertical)
        kx = torch.tensor([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1],
                           [0, 0, 0],
                           [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer('kx', kx.view(1, 1, 3, 3))
        self.register_buffer('ky', ky.view(1, 1, 3, 3))

    def forward(self, x):
        # Accept (B,1,H,W) or (B,C,H,W); if C>1 convert to grayscale by mean
        if x.dim() == 4 and x.size(1) > 1:
            x_gray = x.mean(dim=1, keepdim=True)
        else:
            x_gray = x

        gx = F.conv2d(x_gray, self.kx, padding=1)
        gy = F.conv2d(x_gray, self.ky, padding=1)
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        # normalize per-image to [0,1]
        bmin = grad.view(grad.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
        bmax = grad.view(grad.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
        norm = (grad - bmin) / (bmax - bmin + 1e-6)
        return norm.clamp(0.0, 1.0)


# -----------------------
# Boundary Attention Module (BAM)
# -----------------------
class BAM(nn.Module):
    """Simple boundary attention: project single-channel edge map to feature channels and produce spatial attention."""

    def __init__(self, feat_channels):
        super().__init__()
        # Project edge (1) -> feat_channels with small conv
        self.conv = nn.Conv2d(1, feat_channels, kernel_size=3, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(feat_channels)
        self.act = nn.ReLU(inplace=True)
        # final 1x1 to produce spatial attention map
        self.att_conv = nn.Conv2d(feat_channels, 1, kernel_size=1, bias=True)
        self.sig = nn.Sigmoid()

    def forward(self, feat, edge):
        # feat: (B, C, H, W)
        # edge: (B, 1, H, W)
        e = self.conv(edge)  # (B, C, H, W)
        e = self.bn(e)
        e = self.act(e)
        att = self.sig(self.att_conv(e))  # (B,1,H,W)
        feat_out = feat * att  # spatially reweight feature
        return feat_out, att


# -----------------------
# Channel Attention Module (CAM)
# -----------------------
class CAM(nn.Module):
    """Channel attention module similar to SE but using both avg & max pool.
       We'll use a small bottleneck MLP and shared weights.
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(1, channels // reduction)
        # Shared MLP: implemented as nn.Sequential but used twice with same weights
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W)
        avg = F.adaptive_avg_pool2d(x, 1)  # (B, C, 1, 1)
        maxp = F.adaptive_max_pool2d(x, 1)  # (B, C, 1, 1)
        # Shared MLP on both:
        avg_out = self.fc2(self.relu(self.fc1(avg)))
        max_out = self.fc2(self.relu(self.fc1(maxp)))
        out = avg_out + max_out
        w = self.sig(out)  # (B,C,1,1)
        return x * w, w


# -----------------------
# Projection module
# -----------------------
class ProjectionModule(nn.Module):
    """Project a feature map into a compact embedding vector (z).
       We use conv -> BN -> ReLU -> global pool -> linear to produce a vector z.
    """

    def __init__(self, in_channels, embed_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(embed_dim)
        self.act = nn.ReLU(inplace=True)
        self.fc = nn.Linear(embed_dim, embed_dim, bias=True)  # optional final transform

    def forward(self, feat):
        # feat: (B, C, H, W)
        x = self.conv(feat)  # (B, embed_dim, H, W)
        x = self.bn(x)
        x = self.act(x)
        gp = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)  # (B, embed_dim)
        z = self.fc(gp)  # (B, embed_dim)
        return z, x  # return both pooled embedding and projected feature map


# -----------------------
# Edge Guiding Module (EGM): BAM + CAM + Projection
# -----------------------
class EdgeGuidingModule(nn.Module):
    """Given a feature map and an edge map, produce:
       - enhanced feature (same spatial dims as input)
       - z_eg embedding vector for guidance loss
    """

    def __init__(self, feat_channels, embed_dim):
        super().__init__()
        self.bam = BAM(feat_channels)
        self.cam = CAM(feat_channels, reduction=16)
        self.proj = ProjectionModule(feat_channels, embed_dim)

    def forward(self, feat, edge):
        # feat: (B, C, H, W)  -- segmentation feature (or SAM-projected feature)
        # edge: (B, 1, H, W)
        bam_out, spatial_att = self.bam(feat, edge)  # spatially-weighted
        cam_out, channel_w = self.cam(bam_out)  # channel-weighted
        z_eg, proj_feat = self.proj(cam_out)  # embedding and projected feature
        # Return: enhanced feature (cam_out) and the embedding (z_eg)
        return cam_out, z_eg


class PolypPVT(nn.Module):
    def __init__(self, channel=32):
        super(PolypPVT, self).__init__()

        # --- MODIFICATION: Initialize backbone with 4 input channels (RGB + Depth) ---
        self.backbone = pvt_v2_b0(in_chans=4)

        path = './pretrained_pth/pvt_v2_b0.pth'
        save_model = torch.load(path)
        model_dict = self.backbone.state_dict()

        # --- MODIFICATION: Weight Loading Logic for RGB -> RGBD ---
        state_dict = {}
        for k, v in save_model.items():
            if k in model_dict.keys():
                # Check for input layer weight mismatch
                if k == 'patch_embed1.proj.weight':
                    # v is [64, 3, 7, 7], model expects [64, 4, 7, 7]
                    if v.shape[1] == 3 and model_dict[k].shape[1] == 4:
                        print(f"Adapting {k} from 3 channels to 4 channels (Depth Fusion)...")
                        # Create a zero-initialized tensor for the depth channel
                        # Zeros ensure the depth channel initially has NO effect, preventing noise.
                        depth_weight = torch.zeros(v.shape[0], 1, v.shape[2], v.shape[3], device=v.device)

                        # Concatenate RGB weights + Zero Depth weights
                        v_new = torch.cat([v, depth_weight], dim=1)
                        state_dict[k] = v_new
                    else:
                        state_dict[k] = v
                else:
                    state_dict[k] = v

        model_dict.update(state_dict)
        self.backbone.load_state_dict(model_dict)

        # ---- Get backbone properties dynamically ----
        self.embed_dims = self.backbone.embed_dims  # [64, 128, 320, 512]
        self.channels = channel

        self.Translayer2_0 = BasicConv2d(self.embed_dims[0], channel, 1)
        self.Translayer2_1 = BasicConv2d(self.embed_dims[1], channel, 1)
        self.Translayer3_1 = BasicConv2d(self.embed_dims[2], channel, 1)
        self.Translayer4_1 = BasicConv2d(self.embed_dims[3], channel, 1)

        self.CFM = CFM(channel)
        self.ca = ChannelAttention(self.embed_dims[0])
        self.sa = SpatialAttention()
        self.SAM = SAM()

        self.down05 = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
        self.out_SAM = nn.Conv2d(channel, 1, 1)
        self.out_CFM = nn.Conv2d(channel, 1, 1)

        # ---- Edge Guidance ----
        self.edge_detector = SobelEdgeDetector()
        self.edge_guiding_module = EdgeGuidingModule(channel, self.embed_dims[-1])

    def mask2feat(self, mask):
        return mask.repeat(1, self.channels, 1, 1)

    def forward(self, x, depth=None, sam_mask=None):
        # x: [B, 3, H, W]
        # depth: [B, 1, H, W]

        # --- MODIFICATION: RGB-D Early Fusion ---
        if depth is not None:
            # Concatenate depth to inputs
            x_input = torch.cat([x, depth], dim=1)  # [B, 4, H, W]
        else:
            # Fallback for inference if no depth provided (not recommended)
            # Create dummy zero depth
            dummy_depth = torch.zeros_like(x[:, 0:1, :, :])
            x_input = torch.cat([x, dummy_depth], dim=1)

        # backbone
        pvt = self.backbone(x_input)
        x1 = pvt[0]
        x2 = pvt[1]
        x3 = pvt[2]
        x4 = pvt[3]

        # CIM
        x1 = self.ca(x1) * x1
        cim_feature = self.sa(x1) * x1

        # CFM
        x2_t = self.Translayer2_1(x2)
        x3_t = self.Translayer3_1(x3)
        x4_t = self.Translayer4_1(x4)
        cfm_feature = self.CFM(x4_t, x3_t, x2_t)

        # SAM
        T2 = self.Translayer2_0(cim_feature)
        T2 = self.down05(T2)
        sam_feature = self.SAM(cfm_feature, T2)

        prediction1 = self.out_CFM(cfm_feature)
        prediction2 = self.out_SAM(sam_feature)

        prediction1_8 = F.interpolate(prediction1, scale_factor=8, mode='bilinear')
        prediction2_8 = F.interpolate(prediction2, scale_factor=8, mode='bilinear')

        z_seg = None
        z_sam = None
        if sam_mask is not None:
            sam_mask_resized = F.interpolate(sam_mask, size=prediction2_8.shape[2:], mode='bilinear',
                                             align_corners=False)
            pred_mask = torch.sigmoid(prediction2_8)
            edges_sam = self.edge_detector(sam_mask_resized.detach())
            edges_pred = self.edge_detector(pred_mask.detach())
            feat_sam = self.mask2feat(sam_mask_resized.detach())
            feat_pred = self.mask2feat(pred_mask)
            _, z_sam = self.edge_guiding_module(feat_sam, edges_sam)
            _, z_seg = self.edge_guiding_module(feat_pred, edges_pred)
            z_sam = z_sam.detach()

        return prediction1_8, prediction2_8, z_seg, z_sam


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PolypPVT(channel=32).to(dev)
    inp = torch.randn(1, 3, 352, 352).to(dev)
    # dummy sam mask (teacher) same size as input
    sam_mask = torch.randn(1, 1, 352, 352).to(dev)
    p1, p2, z_seg, z_sam = model(inp, sam_mask=sam_mask)
    print('p1', p1.shape, 'p2', p2.shape, 'z_seg', None if z_seg is None else z_seg.shape, 'z_sam', None if z_sam is None else z_sam.shape)
