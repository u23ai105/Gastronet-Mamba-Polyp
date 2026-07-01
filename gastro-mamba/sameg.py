"""
SAMEG: Foundation-Model Guided SAM Adaptation Framework for Colonoscopy
=======================================================================

Architecture (exactly as in the architecture image):

  Input Colonoscopy Image (H x W x 3)
        |
        +-------> 1. Frozen SAM Image Encoder (ViT-H)       -> SAM Features    (Cs x H/32 x W/32)
        |
        +-------> 2. Frozen GenstoNet Encoder (ViT-B DINOv2) -> GenstoNet Feats (Cg x H/32 x W/32)
        |
        +-------> 3. Frozen Tiny DINOv2 Encoder (ViT-S/14)   -> DINOv2 Features (Cd x H/32 x W/32)
        |
        v
  4. Cross-Attention Adapter (Learnable):
        SAM Features          (Query)
        GenstoNet Features    (Key, Value)  -> Multi-Head Cross-Attention -> (+) residual
        DINOv2 Features       (Key, Value)  -> Multi-Head Cross-Attention -> (+) residual
        -> Fused Features
        |
        v
  5. Mamba Block (Learnable):
        LayerNorm
        -> Mamba (SS2D)
        -> GELU
        -> LayerNorm
        (+) residual from input
        |
        v
  6. SAM Mask Decoder (Learnable):
        Prompt Encoder (Points / Boxes / Text)
        -> Two-Way Transformer
        -> Upsampling Layers
        -> Output Segmentation Mask (H x W)
"""

import sys as _sys, os as _os
_THIS_DIR   = _os.path.dirname(_os.path.abspath(__file__))
_PARENT_DIR = _os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _PARENT_DIR):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import warnings
from typing import Optional, Tuple, List, Type

# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL: mamba_ssm for the real SS2D selective scan
# mamba-ssm 2.x reorganized its API; try multiple import paths.
# ─────────────────────────────────────────────────────────────────────────────
MAMBA_AVAILABLE = False
selective_scan_fn = None
try:
    import mamba_ssm  # verify package is importable at all
    # Try v1.x / v2.0-2.1 location
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        MAMBA_AVAILABLE = True
    except ImportError:
        pass
    # Try v2.2+ location
    if not MAMBA_AVAILABLE:
        try:
            from mamba_ssm.ops.triton.selective_state_update import selective_scan_fn
            MAMBA_AVAILABLE = True
        except ImportError:
            pass
    # Try top-level re-export (some builds)
    if not MAMBA_AVAILABLE:
        try:
            from mamba_ssm import selective_scan_fn  # noqa
            MAMBA_AVAILABLE = True
        except ImportError:
            pass
    if not MAMBA_AVAILABLE:
        warnings.warn(
            "mamba_ssm is installed but selective_scan_fn could not be imported. "
            "MambaBlock will use the Conv fallback. "
        )
except Exception as e:
    import traceback
    print("\n" + "="*60)
    print("MAMBA IMPORT FAILED! FULL TRACEBACK:")
    print(traceback.format_exc())
    print("="*60 + "\n")
    warnings.warn("MambaBlock will use a fallback linear approximation.")
    MAMBA_AVAILABLE = False

try:
    from einops import rearrange
    EINOPS_AVAILABLE = True
except ImportError:
    EINOPS_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 1 ─ Frozen SAM Image Encoder (ViT-H)
# ═══════════════════════════════════════════════════════════════════════════════

class SAMImageEncoder(nn.Module):
    """
    Wraps a SAM ViT image encoder (ViT-B/L/H auto-detected).
    Outputs: [B, 256, H/32, W/32]  (C_s = 256 after SAM's neck)

    The encoder is always kept FROZEN (parameters frozen after loading).

    Important: SAM was trained at 1024×1024 with fixed positional embeddings.
    To handle arbitrary training sizes (e.g. 352×352), we resize input to
    SAM's native resolution before encoding, then resize output to H/32.
    """

    def __init__(self, sam_checkpoint: Optional[str] = None, image_size: int = 1024):
        super().__init__()
        self.image_size = image_size
        self._is_real_encoder = False
        self._sam_img_size = 1024  # default SAM native size

        if sam_checkpoint is not None and os.path.exists(sam_checkpoint):
            print(f"[SAMImageEncoder] Loading SAM checkpoint: {sam_checkpoint}")
            try:
                from segment_anything import sam_model_registry

                # ── Auto-detect ViT variant from checkpoint weight shapes ────────
                _ckpt = torch.load(sam_checkpoint, map_location="cpu")
                _key  = "image_encoder.blocks.0.norm1.weight"
                _dim  = _ckpt.get(_key, _ckpt.get("image_encoder.patch_embed.proj.weight", None))
                if _dim is not None and hasattr(_dim, "shape"):
                    _embed = _dim.shape[0] if _dim.ndim == 1 else _dim.shape[0]
                    model_type = {768: "vit_b", 1024: "vit_l", 1280: "vit_h"}.get(_embed, "vit_h")
                else:
                    model_type = "vit_h"

                # Detect SAM native image size from pos_embed shape
                _pe_key = "image_encoder.pos_embed"
                if _pe_key in _ckpt:
                    _pe_shape = _ckpt[_pe_key].shape  # [1, H_pe, W_pe, embed_dim]
                    self._sam_img_size = _pe_shape[1] * 16  # patch_size=16
                print(f"[SAMImageEncoder] Detected: SAM {model_type}, "
                      f"native_size={self._sam_img_size}×{self._sam_img_size}")
                del _ckpt

                sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
                self.encoder = sam.image_encoder
                self._is_real_encoder = True

                # SAM's image encoder ALWAYS outputs 256 channels because of its neck 
                # (which projects the ViT backbone features down to 256).
                # We expose this as self.embed_dim so the downstream sam_proj layer 
                # gets the correct input channel count.
                self.embed_dim = 256
                print(f"[SAMImageEncoder] SAM {model_type} loaded. output_dim={self.embed_dim}")
            except Exception as e:
                warnings.warn(f"Failed to load SAM: {e}. Using placeholder encoder.")
                self.encoder   = self._build_placeholder(image_size)
                self.embed_dim = 256
        else:
            if sam_checkpoint is not None:
                warnings.warn(f"SAM checkpoint not found at '{sam_checkpoint}'. Using placeholder.")
            self.encoder   = self._build_placeholder(image_size)
            self.embed_dim = 256

        # FREEZE all parameters
        for p in self.parameters():
            p.requires_grad = False

    @staticmethod
    def _build_placeholder(image_size: int) -> nn.Module:
        """Lightweight placeholder when SAM weights are unavailable."""
        return nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=16, stride=16),   # crude patch embed
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=1),
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        Returns: [B, C_s, H/32, W/32]
        """
        B, _, H, W = x.shape

        if self._is_real_encoder:
            # SAM has fixed positional embeddings for its native resolution
            # (typically 1024×1024). We must resize input to match, then
            # resize the output back to the target spatial size.
            sam_sz = self._sam_img_size
            if H != sam_sz or W != sam_sz:
                x_sam = F.interpolate(x, size=(sam_sz, sam_sz),
                                      mode="bilinear", align_corners=False)
            else:
                x_sam = x
            feat = self.encoder(x_sam)  # [B, 256, sam_sz//16, sam_sz//16]
        else:
            feat = self.encoder(x)

        # Ensure output is at H/32, W/32
        target_h, target_w = H // 32, W // 32
        if target_h == 0:
            target_h = 1
        if target_w == 0:
            target_w = 1
        if feat.shape[2] != target_h or feat.shape[3] != target_w:
            feat = F.interpolate(feat, size=(target_h, target_w),
                                 mode="bilinear", align_corners=False)
        return feat



# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 2 ─ Frozen GenstoNet Encoder (Colonoscopy Foundation Model, ViT-B DINOv2)
# ═══════════════════════════════════════════════════════════════════════════════

class GenstoNetEncoder(nn.Module):
    """
    Wraps the GenstoNet ViT-B DINOv2 backbone (pre-trained on colonoscopy).
    Outputs: [B, C_g, H/32, W/32]   (C_g projected to a common dim)

    The encoder is always kept FROZEN.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        img_size: int = 336,
        out_channels: int = 256,
    ):
        super().__init__()
        self.img_size = img_size
        self.out_channels = out_channels

        try:
            import timm
            print("[GenstoNetEncoder] Loading ViT-Base/14 DINOv2 (GenstoNet)...")
            self.vit = timm.create_model(
                "vit_base_patch14_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                img_size=img_size,
            )
            vit_dim = self.vit.embed_dim  # 768

            if weights_path is not None and os.path.exists(weights_path):
                print(f"[GenstoNetEncoder] Loading weights from {weights_path}")
                try:
                    state = torch.load(weights_path, map_location="cpu")
                    sd = state.get("teacher", state)
                    sd = {k.replace("backbone.", ""): v for k, v in sd.items()}
                    msg = self.vit.load_state_dict(sd, strict=False)
                    print(f"[GenstoNetEncoder] {msg}")
                except Exception as e:
                    warnings.warn(f"Weight load failed: {e}")
            else:
                if weights_path:
                    warnings.warn(f"GenstoNet weights not found at {weights_path}.")

        except ImportError:
            warnings.warn("timm not installed. GenstoNetEncoder will use a placeholder.")
            self.vit = None
            vit_dim = 768

        # Linear projection: vit_dim -> out_channels
        self.proj = nn.Linear(vit_dim, out_channels)

        # FREEZE backbone (projection stays learnable – but in the architecture
        # diagram GenstoNet is frozen entirely including proj; keep proj frozen too)
        if self.vit is not None:
            for p in self.vit.parameters():
                p.requires_grad = False
        for p in self.proj.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        Returns: [B, out_channels, H/32, W/32]
        """
        B, _, H, W = x.shape
        # Resize to ViT input size
        if H != self.img_size or W != self.img_size:
            x_resized = F.interpolate(x, size=(self.img_size, self.img_size),
                                       mode="bilinear", align_corners=False)
        else:
            x_resized = x

        if self.vit is not None:
            tokens = self.vit.forward_features(x_resized)  # [B, N+1, 768]
            patch_tokens = tokens[:, 1:, :]                 # drop CLS  [B, N, 768]
        else:
            N = (self.img_size // 14) ** 2
            patch_tokens = torch.zeros(B, N, 768, device=x.device)

        N = patch_tokens.shape[1]
        ph = pw = int(N ** 0.5)

        projected = self.proj(patch_tokens)          # [B, N, out_channels]
        feat = projected.transpose(1, 2).reshape(B, self.out_channels, ph, pw)

        # Resize to H/32 x W/32
        target_h, target_w = H // 32, W // 32
        if feat.shape[2] != target_h or feat.shape[3] != target_w:
            feat = F.interpolate(feat, size=(target_h, target_w),
                                  mode="bilinear", align_corners=False)
        return feat


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 3 ─ Frozen Tiny DINOv2 Encoder (ViT-S/14)
# ═══════════════════════════════════════════════════════════════════════════════

class TinyDINOv2Encoder(nn.Module):
    """
    Tiny DINOv2 (ViT-S/14) – lightweight general-purpose vision foundation model.
    Outputs: [B, C_d, H/32, W/32]

    The encoder is always kept FROZEN.
    """

    def __init__(self, out_channels: int = 256, img_size: int = 224):
        super().__init__()
        self.img_size = img_size
        self.out_channels = out_channels

        try:
            import timm
            print("[TinyDINOv2Encoder] Loading ViT-Small/14 DINOv2 (no network download)...")
            # Try local cache first; if not cached, init with random weights.
            # pretrained=False avoids the 4+ minute HuggingFace timeout on HPC nodes
            # that have no internet access.
            try:
                import os as _os
                _hf_offline = _os.environ.get("HF_HUB_OFFLINE", "0")
                _pretrained = (_hf_offline != "1")  # only attempt if not offline mode
                self.vit = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=_pretrained,
                    num_classes=0,
                    img_size=img_size,
                )
            except Exception:
                # Network unavailable or not cached – use random init
                self.vit = timm.create_model(
                    "vit_small_patch14_dinov2.lvd142m",
                    pretrained=False,
                    num_classes=0,
                    img_size=img_size,
                )
            vit_dim = self.vit.embed_dim   # 384 for ViT-S
            print(f"[TinyDINOv2Encoder] ViT-S loaded (embed_dim={vit_dim}).")
        except Exception as e:
            warnings.warn(f"Failed to load DINOv2 ViT-S: {e}. Using placeholder.")
            self.vit = None
            vit_dim = 384

        self.proj = nn.Linear(vit_dim, out_channels)

        # FREEZE all
        if self.vit is not None:
            for p in self.vit.parameters():
                p.requires_grad = False
        for p in self.proj.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        Returns: [B, out_channels, H/32, W/32]
        """
        B, _, H, W = x.shape
        if H != self.img_size or W != self.img_size:
            x_r = F.interpolate(x, size=(self.img_size, self.img_size),
                                  mode="bilinear", align_corners=False)
        else:
            x_r = x

        if self.vit is not None:
            tokens = self.vit.forward_features(x_r)  # [B, N+1, 384]
            patch_tokens = tokens[:, 1:, :]
        else:
            N = (self.img_size // 14) ** 2
            patch_tokens = torch.zeros(B, N, 384, device=x.device)

        N = patch_tokens.shape[1]
        ph = pw = int(N ** 0.5)

        projected = self.proj(patch_tokens)
        feat = projected.transpose(1, 2).reshape(B, self.out_channels, ph, pw)

        target_h, target_w = H // 32, W // 32
        if feat.shape[2] != target_h or feat.shape[3] != target_w:
            feat = F.interpolate(feat, size=(target_h, target_w),
                                  mode="bilinear", align_corners=False)
        return feat


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 4 ─ Cross-Attention Adapter  (LEARNABLE 🔥)
# ═══════════════════════════════════════════════════════════════════════════════
# Exactly as in the diagram:
#   SAM Features (Query)
#   GenstoNet Features (Key, Value)  → MHCA → (+) residual  ─┐
#   DINOv2 Features (Key, Value)     → MHCA → (+) residual  ─┴→ fused
# ═══════════════════════════════════════════════════════════════════════════════

class CrossAttentionAdapter(nn.Module):
    """
    Multi-source cross-attention adapter.

    For each auxiliary source (GenstoNet, DINOv2):
        query = SAM features
        key & value = source features
        output = query + cross_attention(query, source)

    The two cross-attention outputs are summed (+ the original SAM query)
    to produce the fused feature map.
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim

        # Cross-attention: SAM (Q) ← GenstoNet (K, V)
        self.cross_attn_genstonet = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )

        # Cross-attention: SAM (Q) ← DINOv2 (K, V)
        self.cross_attn_dinov2 = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )

        # Layer norms (pre-norm style)
        self.norm_sam = nn.LayerNorm(embed_dim)
        self.norm_g   = nn.LayerNorm(embed_dim)
        self.norm_d   = nn.LayerNorm(embed_dim)

        # Final projection after fusion
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)

    def _flatten(self, feat: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """[B, C, H, W] -> [B, H*W, C], returns (seq, H, W)"""
        B, C, H, W = feat.shape
        return feat.flatten(2).transpose(1, 2), H, W  # [B, HW, C]

    def _unflatten(self, seq: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """[B, HW, C] -> [B, C, H, W]"""
        B, _, C = seq.shape
        return seq.transpose(1, 2).reshape(B, C, H, W)

    def forward(
        self,
        sam_feat: torch.Tensor,       # [B, Cs, H, W]
        genstonet_feat: torch.Tensor, # [B, Cg, H, W]
        dinov2_feat: torch.Tensor,    # [B, Cd, H, W]
    ) -> torch.Tensor:
        """
        Returns fused features: [B, embed_dim, H, W]
        """
        B, _, H, W = sam_feat.shape

        q, _, _ = self._flatten(sam_feat)        # [B, HW, Cs]
        k_g, _, _ = self._flatten(genstonet_feat)  # [B, HW, Cg]
        k_d, _, _ = self._flatten(dinov2_feat)    # [B, HW, Cd]

        # ── Cross-Attention 1: SAM ← GenstoNet ──────────────────────────────
        q_n  = self.norm_sam(q)
        k_gn = self.norm_g(k_g)
        attn_g, _ = self.cross_attn_genstonet(q_n, k_gn, k_gn)
        fused_g = q + attn_g                # residual (+)

        # ── Cross-Attention 2: SAM ← DINOv2 ─────────────────────────────────
        q_n2  = self.norm_sam(fused_g)
        k_dn  = self.norm_d(k_d)
        attn_d, _ = self.cross_attn_dinov2(q_n2, k_dn, k_dn)
        fused = fused_g + attn_d             # residual (+)

        # Final projection + norm
        fused = self.out_proj(fused)
        fused = self.norm_out(fused)

        return self._unflatten(fused, H, W)  # [B, embed_dim, H, W]


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 5 ─ Mamba Block  (LEARNABLE 🔥)
# ═══════════════════════════════════════════════════════════════════════════════
# Exactly as in the diagram:
#   Input ──┐
#           ↓
#       LayerNorm
#           ↓
#       Mamba (SS2D)
#           ↓
#          GELU
#           ↓
#       LayerNorm
#           ↓
#   fused + Input   (+) residual
# ═══════════════════════════════════════════════════════════════════════════════

class SS2DMamba(nn.Module):
    """
    2-D Selective State-Space Model (SS2D) as used in VMamba / MambaND.
    Processes a spatial feature map by scanning along 4 directions
    (left-to-right, right-to-left, top-to-bottom, bottom-to-top) and
    merging the results.

    When mamba_ssm is NOT installed we fall back to a depth-wise conv
    that has a similar receptive field but no state-space dynamics.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        if MAMBA_AVAILABLE:
            # Proper selective-scan projections
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

            A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner))

            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner, out_channels=self.d_inner,
                kernel_size=d_conv, padding=d_conv - 1, groups=self.d_inner, bias=True
            )
        else:
            # Fallback: depth-wise conv approximation
            self.dw_conv = nn.Sequential(
                nn.Conv2d(d_model, self.d_inner, 1),
                nn.Conv2d(self.d_inner, self.d_inner, 3, padding=1, groups=self.d_inner),
                nn.Conv2d(self.d_inner, d_model, 1),
            )

    def _scan_1d(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run selective scan on a sequence.

        Input:
            x : [B, d_inner, L]

        Output:
            y : [B, d_inner, L]
        """
        if not MAMBA_AVAILABLE:
            return x

        L = x.shape[-1]

        # ------------------------------------------------------------------
        # Depth-wise convolution
        # IMPORTANT:
        # Use the Conv1d layer directly because it already has
        # padding=d_conv-1.
        # Then crop back to the original sequence length.
        # ------------------------------------------------------------------
        x = self.conv1d(x)          # [B, d_inner, L + d_conv - 1]
        x = x[:, :, :L]             # Restore original length
        x = F.silu(x)

        # ------------------------------------------------------------------
        # SSM parameters
        # ------------------------------------------------------------------
        x_dbl = self.x_proj(x.transpose(1, 2))

        dt, B_s, C_s = torch.split(
            x_dbl,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1,
        )

        dt = F.softplus(self.dt_proj(dt)).transpose(1, 2)

        B_s = B_s.transpose(1, 2).contiguous()
        C_s = C_s.transpose(1, 2).contiguous()

        A = -torch.exp(self.A_log.float())

        y = selective_scan_fn(
            x,
            dt,
            A,
            B_s,
            C_s,
            self.D.float(),
            z=None,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=None,
        )

        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, d_model]  (flattened spatial tokens)
        Returns: [B, L, d_model]
        """
        if not MAMBA_AVAILABLE:
            # Fallback: reconstruct spatial shape, apply DW conv, flatten back
            return x  # will be handled by MambaBlock fallback

        B, L, _ = x.shape
        xz = self.in_proj(x)                            # [B, L, 2*d_inner]
        x_part, z = xz.chunk(2, dim=-1)                 # each [B, L, d_inner]

        x_seq = x_part.transpose(1, 2)                  # [B, d_inner, L]

        # Four-direction scan (SS2D: scan 4 directions and merge)
        # Direction 1: forward
        y1 = self._scan_1d(x_seq)
        # Direction 2: backward
        y2 = self._scan_1d(x_seq.flip(-1)).flip(-1)
        # Combine (average of 2 directions; could be 4 but 2 is common)
        y = (y1 + y2) * 0.5                             # [B, d_inner, L]

        print("y shape :", y.shape)
        print("z shape :", z.transpose(1, 2).shape)

        y = y * F.silu(z.transpose(1, 2))               # gate with z
        y = self.out_proj(y.transpose(1, 2))             # [B, L, d_model]
        return y


class MambaBlock(nn.Module):
    """
    Mamba Block as shown in the architecture diagram (Block 5):

        Input ──┐
                ↓
            LayerNorm
                ↓
            Mamba (SS2D)
                ↓
               GELU
                ↓
            LayerNorm
                ↓
        fused + Input   (+) residual connection
    """

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.norm1  = nn.LayerNorm(dim)
        self.norm2  = nn.LayerNorm(dim)
        self.act    = nn.GELU()

        if MAMBA_AVAILABLE:
            self.mamba = SS2DMamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        else:
            # Fallback: Conv-based approximation with similar design
            inner = int(expand * dim)
            self.mamba = nn.Sequential(
                nn.Conv2d(dim, inner, 1),
                nn.Conv2d(inner, inner, 3, padding=1, groups=inner),  # depth-wise
                nn.GELU(),
                nn.Conv2d(inner, dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]  spatial feature map
        Returns: [B, C, H, W]
        """
        B, C, H, W = x.shape
        identity = x

        if MAMBA_AVAILABLE:
            # Flatten to sequence
            seq = x.flatten(2).transpose(1, 2)          # [B, HW, C]
            seq = self.norm1(seq)
            seq = self.mamba(seq)                        # [B, HW, C]
            seq = self.act(seq)
            seq = self.norm2(seq)
            out = seq.transpose(1, 2).reshape(B, C, H, W)
        else:
            # Fallback Conv path
            normed = self.norm1(x.flatten(2).transpose(1, 2))
            normed = normed.transpose(1, 2).reshape(B, C, H, W)
            out_conv = self.mamba(normed)                # [B, C, H, W]
            out = self.act(out_conv)
            out = self.norm2(out.flatten(2).transpose(1, 2))
            out = out.transpose(1, 2).reshape(B, C, H, W)

        return out + identity  # residual (+)


# ═══════════════════════════════════════════════════════════════════════════════
# BLOCK 6 ─ Mask Decoder  (LEARNABLE 🔥)
# ═══════════════════════════════════════════════════════════════════════════════
# As in the diagram:
#   Prompt Encoder (Points / Boxes / Text) [sparse & dense prompts]
#   → Two-Way Transformer (SAM-style)
#   → Upsampling Layers
#   → Output Segmentation Mask (H x W)
#
# We implement a lightweight version that mirrors the SAM mask decoder
# structure exactly as described in the architecture.
# ═══════════════════════════════════════════════════════════════════════════════

class PromptEncoder(nn.Module):
    """
    Encodes sparse (point / box) and dense (mask) prompts into embeddings.
    Simplified version mirroring SAM's PromptEncoder concept.
    """

    def __init__(self, embed_dim: int = 256, image_embedding_size: Tuple[int, int] = (32, 32)):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_embedding_size = image_embedding_size  # (H/32, W/32)

        # Learnable token for "no prompt" case
        self.no_mask_embed = nn.Embedding(1, embed_dim)

        # Dense mask downsampler (for dense prompt / mask)
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, embed_dim // 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=1),
        )

        # Point / box sparse prompt embedder
        self.point_embeddings = nn.ModuleList(
            [nn.Embedding(1, embed_dim) for _ in range(4)]
        )  # foreground, background, top-left, bottom-right
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

    def forward(
        self,
        dense_mask: Optional[torch.Tensor] = None,    # [B, 1, H, W] or None
        actual_size: Optional[Tuple[int, int]] = None, # actual (Hf, Wf) of image embeddings
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            sparse_embeddings: [B, 0, embed_dim]  (empty; no points/boxes given)
            dense_embeddings:  [B, embed_dim, Hf, Wf]  – always matches actual_size
        """
        # Use the actual spatial size if provided; otherwise fall back to fixed init size
        Hf, Wf = actual_size if actual_size is not None else self.image_embedding_size
        B = dense_mask.shape[0] if dense_mask is not None else 1

        # Sparse: empty (no point/box prompts by default)
        sparse = torch.zeros(B, 0, self.embed_dim, device=self._device())

        # Dense: either from downscaled mask or from "no-mask" embed
        if dense_mask is not None:
            dense = self.mask_downscaling(dense_mask)
            # Ensure it matches the actual feature map size
            if dense.shape[2:] != (Hf, Wf):
                dense = F.interpolate(dense, size=(Hf, Wf), mode="bilinear", align_corners=False)
        else:
            # Broadcast the learned "no-mask" token to the actual spatial size
            dense = self.no_mask_embed.weight.reshape(1, self.embed_dim, 1, 1)
            dense = dense.expand(B, -1, Hf, Wf).contiguous()

        return sparse, dense

    def _device(self):
        return self.no_mask_embed.weight.device


class TwoWayAttentionBlock(nn.Module):
    """
    A single two-way attention block from SAM's mask decoder.

    Performs:
      1. Self-attention on the token set (queries)
      2. Cross-attention: tokens → image embedding
      3. MLP on tokens
      4. Cross-attention: image embedding → tokens
    """

    def __init__(
        self,
        embedding_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 2048,
        skip_first_layer_pe: bool = False,
    ):
        super().__init__()
        self.skip_first_layer_pe = skip_first_layer_pe

        # 1. Self-attention on tokens
        self.self_attn = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embedding_dim)

        # 2. Cross-attention: token (Q) → image (K, V)
        self.cross_attn_token_to_image = nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embedding_dim)

        # 3. MLP on tokens
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_dim, embedding_dim),
        )
        self.norm3 = nn.LayerNorm(embedding_dim)

        # 4. Cross-attention: image (Q) → token (K, V)
        self.cross_attn_image_to_token = nn.MultiheadAttention(
            embedding_dim, num_heads, batch_first=True
        )
        self.norm4 = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        queries: torch.Tensor,         # [B, N_q, C]
        keys: torch.Tensor,            # [B, N_k, C]  (image embedding tokens)
        query_pe: Optional[torch.Tensor] = None,
        key_pe: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Self-attention on queries
        if self.skip_first_layer_pe:
            q = k = queries
        else:
            q = k = queries + (query_pe if query_pe is not None else 0)

        attn_out, _ = self.self_attn(q, k, queries)
        queries = self.norm1(queries + attn_out)

        # 2. Cross-attention: token → image
        q = queries + (query_pe if query_pe is not None else 0)
        k = keys    + (key_pe   if key_pe   is not None else 0)
        attn_out, _ = self.cross_attn_token_to_image(q, k, keys)
        queries = self.norm2(queries + attn_out)

        # 3. MLP on tokens
        queries = self.norm3(queries + self.mlp(queries))

        # 4. Cross-attention: image → token
        q = keys    + (key_pe   if key_pe   is not None else 0)
        k = queries + (query_pe if query_pe is not None else 0)
        attn_out, _ = self.cross_attn_image_to_token(q, k, queries)
        keys = self.norm4(keys + attn_out)

        return queries, keys


class TwoWayTransformer(nn.Module):
    """
    SAM-style Two-Way Transformer decoder.
    Stacks multiple TwoWayAttentionBlocks.
    """

    def __init__(
        self,
        depth: int = 2,
        embedding_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 2048,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            TwoWayAttentionBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                skip_first_layer_pe=(i == 0),
            )
            for i in range(depth)
        ])
        self.final_attn = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)
        self.norm_final = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        image_embedding: torch.Tensor,   # [B, C, Hf, Wf]
        image_pe: torch.Tensor,          # [B, C, Hf, Wf]
        point_embedding: torch.Tensor,   # [B, N, C]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            queries: [B, N, C]
            keys:    [B, Hf*Wf, C]
        """
        B, C, Hf, Wf = image_embedding.shape
        # Flatten image embedding to sequence
        img_seq  = image_embedding.flatten(2).transpose(1, 2)  # [B, HW, C]
        img_pe   = image_pe.flatten(2).transpose(1, 2)         # [B, HW, C]

        queries = point_embedding   # [B, N, C]
        keys    = img_seq           # [B, HW, C]

        for layer in self.layers:
            queries, keys = layer(queries, keys, query_pe=None, key_pe=img_pe)

        # Final cross-attention: token → image
        q = queries
        k = v = keys + img_pe
        attn_out, _ = self.final_attn(q, k, v)
        queries = self.norm_final(queries + attn_out)

        return queries, keys


class MaskDecoder(nn.Module):
    """
    SAM-style Mask Decoder (Block 6 in the architecture diagram):

        image features  ───┐
        prompt (dense)  ───┤
                           ↓
                 Prompt Encoder
                           ↓
               Two-Way Transformer
                           ↓
               Upsampling Layers (× 4 up to H×W)
                           ↓
             Output Segmentation Mask (H × W)
    """

    def __init__(
        self,
        transformer_dim: int = 256,
        transformer_depth: int = 2,
        transformer_heads: int = 8,
        transformer_mlp_dim: int = 2048,
        num_mask_tokens: int = 4,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
        image_size: int = 1024,
    ):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.image_size = image_size

        # Learnable mask tokens + IoU token
        self.iou_token = nn.Embedding(1, transformer_dim)
        self.mask_tokens = nn.Embedding(num_mask_tokens, transformer_dim)
        self.num_mask_tokens = num_mask_tokens

        # Prompt Encoder
        self.prompt_encoder = PromptEncoder(
            embed_dim=transformer_dim,
            image_embedding_size=(image_size // 32, image_size // 32),
        )

        # Two-Way Transformer
        self.transformer = TwoWayTransformer(
            depth=transformer_depth,
            embedding_dim=transformer_dim,
            num_heads=transformer_heads,
            mlp_dim=transformer_mlp_dim,
        )

        # Upsampling Layers: Hf × Wf → Hf*4 × Wf*4
        # NOTE: GroupNorm(1, C) = LayerNorm over spatial dims but WITHOUT fixed shape,
        #       so it works at any resolution (crucial for multi-scale training).
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            nn.GroupNorm(1, transformer_dim // 4),   # spatially-invariant ← replaces fixed LayerNorm
            nn.GELU(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )  # produces [B, C//8, Hf*4, Wf*4]

        # Per-mask prediction heads (one MLP per mask token)
        self.output_hypernetworks_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(transformer_dim, transformer_dim),
                nn.ReLU(),
                nn.Linear(transformer_dim, transformer_dim // 8),
            )
            for _ in range(num_mask_tokens)
        ])

        # IoU prediction head
        self.iou_prediction_head = nn.Sequential(
            *[nn.Sequential(nn.Linear(iou_head_hidden_dim, iou_head_hidden_dim), nn.ReLU())
              for _ in range(iou_head_depth - 1)],
            nn.Linear(iou_head_hidden_dim, num_mask_tokens),
        )

        # Positional embedding for image features (simple learned)
        self.pe_layer = nn.Parameter(
            torch.zeros(1, transformer_dim, image_size // 32, image_size // 32)
        )
        nn.init.trunc_normal_(self.pe_layer, std=0.02)

    def forward(
        self,
        image_embeddings: torch.Tensor,          # [B, C, Hf, Wf]
        dense_prompt_mask: Optional[torch.Tensor] = None,  # [B, 1, H, W] or None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            masks:     [B, num_mask_tokens, H_orig, W_orig]  (logits)
            iou_pred:  [B, num_mask_tokens]
        """
        B = image_embeddings.shape[0]
        Hf, Wf = image_embeddings.shape[2], image_embeddings.shape[3]

        # Adapt PE to actual feature map size
        image_pe = F.interpolate(
            self.pe_layer.expand(B, -1, -1, -1),
            size=(Hf, Wf), mode="bilinear", align_corners=False
        )

        # ── Prompt Encoder ──────────────────────────────────────────────────
        # Resize dense_prompt_mask if provided
        if dense_prompt_mask is not None:
            dense_pm = F.interpolate(dense_prompt_mask, size=(Hf * 4, Wf * 4),
                                      mode="bilinear", align_corners=False)
        else:
            dense_pm = None
        # Pass actual (Hf, Wf) so the no-mask embed expands to the right size
        # regardless of the image_size used at __init__ time.
        _, dense_embeddings = self.prompt_encoder(dense_pm, actual_size=(Hf, Wf))

        # Fuse image embeddings with dense prompt embeddings
        # Both are now guaranteed to be [B, C, Hf, Wf]
        fused_image = image_embeddings + dense_embeddings

        # Prepare token set: [IoU token, mask_token_0, ..., mask_token_{K-1}]
        tokens = torch.cat(
            [self.iou_token.weight.unsqueeze(0).expand(B, -1, -1),
             self.mask_tokens.weight.unsqueeze(0).expand(B, -1, -1)],
            dim=1,
        )  # [B, 1+K, C]

        # ── Two-Way Transformer ──────────────────────────────────────────────
        hs, img_feat = self.transformer(fused_image, image_pe, tokens)
        iou_token_out   = hs[:, 0, :]           # [B, C]
        mask_tokens_out = hs[:, 1:, :]          # [B, K, C]

        # ── Upsampling Layers ────────────────────────────────────────────────
        # Reshape image features back to spatial
        img_feat_spatial = img_feat.transpose(1, 2).reshape(B, self.transformer_dim, Hf, Wf)
        upscaled = self.output_upscaling(img_feat_spatial)  # [B, C//8, Hf*4, Wf*4]

        # ── Per-mask MLP + dot-product with upscaled features ────────────────
        hyper_in_list = []
        for i in range(self.num_mask_tokens):
            hyper = self.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            hyper_in_list.append(hyper)
        hyper_in = torch.stack(hyper_in_list, dim=1)  # [B, K, C//8]

        # [B, K, H', W'] via einsum
        masks = torch.einsum("bkc,bchw->bkhw", hyper_in, upscaled)  # [B, K, H', W']

        # ── IoU predictions ──────────────────────────────────────────────────
        iou_pred = self.iou_prediction_head(iou_token_out)  # [B, K]

        return masks, iou_pred


# ═══════════════════════════════════════════════════════════════════════════════
# TOP-LEVEL: SAMEG
# Foundation-Model Guided SAM Adaptation Framework for Colonoscopy
# ═══════════════════════════════════════════════════════════════════════════════

class SAMEG(nn.Module):
    """
    Foundation-Model Guided SAM Adaptation Framework for Colonoscopy (SAMEG).

    Full pipeline exactly as shown in the architecture diagram:

        Input (H × W × 3)
          │
          ├──► 1. Frozen SAM Image Encoder (ViT-H)          → SAM Features    [B, Cs, H/32, W/32]
          │
          ├──► 2. Frozen GenstoNet Encoder (ViT-B DINOv2)   → GenstoNet Feats [B, Cg, H/32, W/32]
          │
          ├──► 3. Frozen Tiny DINOv2 Encoder (ViT-S/14)     → DINOv2 Features [B, Cd, H/32, W/32]
          │
          │         [All three features ────────────────────────────────────┐]
          │                                                                 ▼
          │                              4. Cross-Attention Adapter (Learnable 🔥)
          │                                 SAM (Q), GenstoNet (K,V) → MHCA → (+)
          │                                 SAM (Q), DINOv2    (K,V) → MHCA → (+)
          │                                          ↓
          │                              5. Mamba Block (Learnable 🔥)
          │                                 LayerNorm → SS2D → GELU → LayerNorm → (+) residual
          │                                          ↓
          │                              6. Mask Decoder (Learnable 🔥)
          │                                 Prompt Encoder → Two-Way Transformer
          │                                 → Upsampling Layers
          │                                          ↓
          └──────────────────────────────── Output Segmentation Mask (H × W)

    Args:
        embed_dim:          Common channel dim for cross-attention & Mamba (default 256).
        num_heads:          Number of attention heads in Cross-Attention Adapter.
        sam_checkpoint:     Path to SAM ViT-H checkpoint (.pth).
        gastronet_weights:  Path to GenstoNet DINOv2 weights (.pth).
        dinov2_img_size:    Input size for DINOv2 ViT-S (default 224).
        gastronet_img_size: Input size for GenstoNet ViT-B (default 336).
        image_size:         Original colonoscopy image size (default 1024).
        mamba_d_state:      State dimension for Mamba SSM.
        mamba_expand:       Expansion ratio for Mamba.
        decoder_depth:      Number of Two-Way Transformer layers.
        num_mask_tokens:    Number of output mask candidates (default 4, like SAM).
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        sam_checkpoint: Optional[str] = None,
        gastronet_weights: Optional[str] = None,
        dinov2_img_size: int = 224,
        gastronet_img_size: int = 336,
        image_size: int = 1024,
        mamba_d_state: int = 16,
        mamba_expand: int = 2,
        decoder_depth: int = 2,
        num_mask_tokens: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_size = image_size

        # ── 1. Frozen SAM Image Encoder ─────────────────────────────────────
        self.sam_encoder = SAMImageEncoder(
            sam_checkpoint=sam_checkpoint,
            image_size=image_size,
        )

        # ── 2. Frozen GenstoNet Encoder ──────────────────────────────────────
        self.genstonet_encoder = GenstoNetEncoder(
            weights_path=gastronet_weights,
            img_size=gastronet_img_size,
            out_channels=embed_dim,
        )

        # ── 3. Frozen Tiny DINOv2 Encoder ───────────────────────────────────
        self.dinov2_encoder = TinyDINOv2Encoder(
            out_channels=embed_dim,
            img_size=dinov2_img_size,
        )

        # Channel adapter: SAM features → embed_dim
        # SAM ViT-H embed_dim = 256 (after its own neck) but may differ.
        self.sam_proj = nn.Sequential(
            nn.Conv2d(self.sam_encoder.embed_dim, embed_dim, kernel_size=1),
            nn.GELU(),
        )

        # ── 4. Cross-Attention Adapter (Learnable) ───────────────────────────
        self.cross_attention = CrossAttentionAdapter(
            embed_dim=embed_dim,
            num_heads=num_heads,
        )

        # ── 5. Mamba Block (Learnable) ───────────────────────────────────────
        self.mamba_block = MambaBlock(
            dim=embed_dim,
            d_state=mamba_d_state,
            expand=mamba_expand,
        )

        # ── 6. Mask Decoder (Learnable) ──────────────────────────────────────
        self.mask_decoder = MaskDecoder(
            transformer_dim=embed_dim,
            transformer_depth=decoder_depth,
            transformer_heads=num_heads,
            num_mask_tokens=num_mask_tokens,
            image_size=image_size,
        )

    # ─────────────────────────────────────────────────────────────────────────
    def forward(
        self,
        x: torch.Tensor,                                  # [B, 3, H, W]
        dense_prompt_mask: Optional[torch.Tensor] = None, # [B, 1, H, W] optional
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass.

        Args:
            x:                  Input colonoscopy image [B, 3, H, W].
            dense_prompt_mask:  Optional prior mask prompt [B, 1, H, W].

        Returns:
            masks:    Segmentation logits [B, num_mask_tokens, H/8, W/8].
                      Upsample to (H, W) externally for final mask.
            iou_pred: Predicted IoU scores [B, num_mask_tokens].
        """
        # ── Stage 1: Three frozen encoders ──────────────────────────────────
        sam_feat       = self.sam_encoder(x)        # [B, Cs, H/32, W/32]
        genstonet_feat = self.genstonet_encoder(x)  # [B, embed_dim, H/32, W/32]
        dinov2_feat    = self.dinov2_encoder(x)     # [B, embed_dim, H/32, W/32]

        # Project SAM features to embed_dim
        sam_feat_proj = self.sam_proj(sam_feat)     # [B, embed_dim, H/32, W/32]

        # ── Stage 4: Cross-Attention Adapter ────────────────────────────────
        fused = self.cross_attention(
            sam_feat       = sam_feat_proj,
            genstonet_feat = genstonet_feat,
            dinov2_feat    = dinov2_feat,
        )  # [B, embed_dim, H/32, W/32]

        # ── Stage 5: Mamba Block ─────────────────────────────────────────────
        mamba_out = self.mamba_block(fused)         # [B, embed_dim, H/32, W/32]

        # ── Stage 6: Mask Decoder ────────────────────────────────────────────
        masks, iou_pred = self.mask_decoder(
            image_embeddings   = mamba_out,
            dense_prompt_mask  = dense_prompt_mask,
        )  # [B, K, H/8, W/8], [B, K]

        return masks, iou_pred

    def predict_masks(
        self,
        x: torch.Tensor,
        dense_prompt_mask: Optional[torch.Tensor] = None,
        output_size: Optional[Tuple[int, int]] = None,
        best_mask_only: bool = True,
    ) -> torch.Tensor:
        """
        Convenience method: returns the final binary/probabilistic mask(s).

        Args:
            x:                Input image [B, 3, H, W].
            dense_prompt_mask: Optional mask hint [B, 1, H, W].
            output_size:      If given, upsample to this (H, W). Defaults to x.shape[2:].
            best_mask_only:   If True, return only the mask with highest predicted IoU.

        Returns:
            [B, 1, H, W] if best_mask_only else [B, K, H, W]  (sigmoid probabilities)
        """
        masks_logits, iou_pred = self.forward(x, dense_prompt_mask)

        # Upsample to original resolution
        if output_size is None:
            output_size = (x.shape[2], x.shape[3])
        masks = F.interpolate(masks_logits, size=output_size, mode="bilinear", align_corners=False)
        masks = torch.sigmoid(masks)

        if best_mask_only:
            best_idx = iou_pred.argmax(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            best_idx = best_idx.expand(-1, -1, *masks.shape[2:])
            masks = masks.gather(dim=1, index=best_idx)  # [B, 1, H, W]

        return masks


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK SMOKE TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("SAMEG Architecture Smoke Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model without any pretrained weights
    model = SAMEG(
        embed_dim=256,
        num_heads=8,
        sam_checkpoint=None,       # set real path on HPC
        gastronet_weights=None,    # set real path on HPC
        dinov2_img_size=224,
        gastronet_img_size=336,
        image_size=352,            # common polyp seg training size
        mamba_d_state=16,
        mamba_expand=2,
        decoder_depth=2,
        num_mask_tokens=4,
    ).to(device)

    # Parameter count
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    print(f"\nTotal parameters  : {total:,}")
    print(f"Trainable (🔥)    : {trainable:,}")
    print(f"Frozen    (❄️ )   : {frozen:,}")

    # Forward pass
    B, H, W = 2, 352, 352
    dummy_img = torch.randn(B, 3, H, W).to(device)

    print(f"\nInput : {dummy_img.shape}")

    with torch.no_grad():
        masks_logits, iou_pred = model(dummy_img)

    print(f"Output masks (logits) : {masks_logits.shape}  "
          f"(expected [B={B}, K=4, ~{H//8}, ~{W//8}])")
    print(f"Output IoU pred       : {iou_pred.shape}  "
          f"(expected [B={B}, K=4])")

    # Best-mask prediction
    pred_mask = model.predict_masks(dummy_img, output_size=(H, W), best_mask_only=True)
    print(f"Best mask (sigmoid)   : {pred_mask.shape}  "
          f"(expected [B={B}, 1, {H}, {W}])")
    print(f"Mask value range      : [{pred_mask.min():.3f}, {pred_mask.max():.3f}]")

    print("\n✓  SAMEG smoke test passed!\n")
    print("Architecture summary:")
    print("  1. SAMImageEncoder    – Frozen ViT-H (or placeholder)")
    print("  2. GenstoNetEncoder   – Frozen ViT-B DINOv2 (GenstoNet)")
    print("  3. TinyDINOv2Encoder  – Frozen ViT-S/14")
    print("  4. CrossAttentionAdapter – Learnable 🔥 (SAM Q, GenstoNet/DINOv2 K,V)")
    print("  5. MambaBlock         – Learnable 🔥 (LayerNorm → SS2D → GELU → LayerNorm + residual)")
    print("  6. MaskDecoder        – Learnable 🔥 (PromptEncoder → TwoWayTransformer → Upsample)")
