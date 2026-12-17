import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model


class SwinGlobalAnalysis(nn.Module):

    def __init__(self, num_classes=2, img_size=512, pretrained=True):
        super().__init__()
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)

        if pretrained:
            try:
                self.backbone = create_model(
                    'swin_base_patch4_window7_224.ms_in22k',
                    pretrained=True,
                    num_classes=0,
                    img_size=self.img_size,
                )
            except Exception:
                self.backbone = create_model(
                    'swin_base_patch4_window7_224',
                    pretrained=True,
                    num_classes=0,
                    img_size=self.img_size,
                )
        else:
            self.backbone = create_model(
                'swin_base_patch4_window7_224',
                pretrained=False,
                num_classes=0,
                img_size=self.img_size,
            )

        pe = getattr(self.backbone, 'patch_embed', None)
        if pe is not None:
            pe.img_size = (self.img_size, self.img_size)
            try:
                patch = pe.patch_size if isinstance(pe.patch_size, int) else pe.patch_size[0]
                pe.grid_size = (self.img_size // patch, self.img_size // patch)
            except Exception:
                pass

        self.feature_dim = int(getattr(self.backbone, "num_features", 1024))
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self._last_stage_attention = None
        self._register_attention_hook()

    def _register_attention_hook(self):
        try:
            layers = getattr(self.backbone, "layers", None)
            if layers is None:
                return
            last_layer = layers[-1]
            blocks = getattr(last_layer, "blocks", None)
            if blocks is None:
                return
            last_block = blocks[-1]
            attn = getattr(last_block, "attn", None)
            attn_drop = getattr(attn, "attn_drop", None)
            if attn_drop is not None:
                attn_drop.register_forward_pre_hook(self._capture_attention)
        except Exception:
            pass

    def _capture_attention(self, module, inputs):
        if inputs:
            self._last_stage_attention = inputs[0].detach()

    def _ensure_classifier(self, c: int, device):
        if not hasattr(self, "classifier") or self.classifier is None:
            self.classifier = nn.Linear(c, self.num_classes).to(device)
            self.feature_dim = c

    def _get_classifier_weights(self):
        if hasattr(self.classifier, '__getitem__') and isinstance(self.classifier, nn.Sequential):
            linear_modules = [module for module in self.classifier.children() if isinstance(module, nn.Linear)]
            if len(linear_modules) >= 2:
                return (
                    linear_modules[-2].weight,
                    linear_modules[-2].bias,
                    linear_modules[-1].weight,
                    linear_modules[-1].bias,
                )
        if isinstance(self.classifier, nn.Linear):
            return None, None, self.classifier.weight, self.classifier.bias
        raise RuntimeError("A final Linear classification layer is required")

    def _pool_and_fmap(self, feats: torch.Tensor):
        if feats.dim() == 4 and feats.shape[1] >= 256:
            B, C, H, W = feats.shape
            pooled = self.global_pool(feats).flatten(1)
            return pooled, feats, C

        if feats.dim() == 4 and feats.shape[-1] >= 256:
            B, H, W, C = feats.shape
            feats = feats.permute(0, 3, 1, 2).contiguous()
            pooled = self.global_pool(feats).flatten(1)
            return pooled, feats, C

        if feats.dim() == 3:
            B, L, C = feats.shape
            pooled = feats.mean(dim=1)
            s = int(math.sqrt(L))
            fmap = feats.transpose(1, 2).contiguous().view(B, C, s, s) if s * s == L else feats.transpose(1, 2).contiguous().view(B, C, 1, L)
            return pooled, fmap, C

        if feats.dim() == 2:
            B, C = feats.shape
            pooled = feats
            fmap = feats.unsqueeze(-1).unsqueeze(-1)
            return pooled, fmap, C

        raise RuntimeError(f"Unsupported feature shape: {tuple(feats.shape)}")

    def _make_cam_32(self, fmap: torch.Tensor, class_ix=None):
        B, C, H, W = fmap.shape
        if class_ix is None:
            class_ix = 1 if self.num_classes > 1 else 0
        class_ix = int(max(0, min(self.num_classes - 1, class_ix)))

        hidden_weight, hidden_bias, final_weight, _ = self._get_classifier_weights()

        if hidden_weight is not None:
            if hidden_weight.shape[1] != C:
                raise RuntimeError(
                    f"Cannot create CAM: hidden classifier feature dimension "
                    f"{hidden_weight.shape[1]} does not match feature map channels {C}"
                )
            hidden_map = F.conv2d(
                fmap,
                hidden_weight.unsqueeze(-1).unsqueeze(-1),
                hidden_bias,
            )
            hidden_map = F.relu(hidden_map)
            cam = (hidden_map * final_weight[class_ix].view(1, -1, 1, 1)).sum(dim=1)
        else:
            if final_weight.shape[1] != C:
                raise RuntimeError(
                    f"Cannot create CAM: classifier feature dimension "
                    f"{final_weight.shape[1]} does not match feature map channels {C}"
                )
            cam = (fmap * final_weight[class_ix].view(1, -1, 1, 1)).sum(dim=1)

        cam = F.relu(cam)
        cam_32 = F.interpolate(cam.unsqueeze(1), size=(32, 32),
                               mode='bilinear', align_corners=False).squeeze(1)

        cam_min = cam_32.amin(dim=(1, 2), keepdim=True)
        cam_max = cam_32.amax(dim=(1, 2), keepdim=True)
        cam_32 = (cam_32 - cam_min) / (cam_max - cam_min + 1e-8)
        return cam_32

    def _make_uncertainty_map(self, fmap: torch.Tensor):
        B, C, H, W = fmap.shape
        hidden_weight, hidden_bias, final_weight, final_bias = self._get_classifier_weights()

        if hidden_weight is not None:
            if hidden_weight.shape[1] != C:
                raise RuntimeError(
                    f"Cannot create uncertainty map: hidden classifier feature dimension "
                    f"{hidden_weight.shape[1]} does not match feature map channels {C}"
                )
            hidden_map = F.conv2d(
                fmap,
                hidden_weight.unsqueeze(-1).unsqueeze(-1),
                hidden_bias,
            )
            hidden_map = F.relu(hidden_map)
            logits_map = F.conv2d(
                hidden_map,
                final_weight.unsqueeze(-1).unsqueeze(-1),
                final_bias,
            )
        else:
            if final_weight.shape[1] != C:
                raise RuntimeError(
                    f"Cannot create uncertainty map: classifier feature dimension "
                    f"{final_weight.shape[1]} does not match feature map channels {C}"
                )
            logits_map = F.conv2d(
                fmap,
                final_weight.unsqueeze(-1).unsqueeze(-1),
                final_bias,
            )

        probs_map = F.softmax(logits_map, dim=1)
        max_probs = probs_map.amax(dim=1, keepdim=True)
        uncertainty = 1.0 - max_probs

        umin = uncertainty.amin(dim=(2, 3), keepdim=True)
        umax = uncertainty.amax(dim=(2, 3), keepdim=True)
        uncertainty_n = (uncertainty - umin) / (umax - umin + 1e-8)
        return uncertainty_n

    def _make_attention_map_32(self, batch_size: int):
        attn = self._last_stage_attention
        if attn is None:
            return None

        try:
            if attn.dim() != 4:
                return None
            # Swin attention shape: [batch * windows, heads, query, key]
            avg_heads_keys = attn.mean(dim=(1, 3))
            total = avg_heads_keys.shape[0]
            n_windows = max(1, total // batch_size)
            if avg_heads_keys.shape[0] != batch_size * n_windows:
                return None

            n_tokens = avg_heads_keys.shape[1]
            side = int(math.sqrt(n_tokens))
            if side * side != n_tokens:
                return None

            avg_heads_keys = avg_heads_keys.reshape(batch_size, n_windows, side, side)
            grid_side = int(math.sqrt(n_windows))
            if grid_side * grid_side != n_windows:
                avg_windows = avg_heads_keys.mean(dim=1)
            else:
                avg_windows = torch.cat([
                    torch.cat([
                        avg_heads_keys[:, gy * grid_side + gx]
                        for gx in range(grid_side)
                    ], dim=2)
                    for gy in range(grid_side)
                ], dim=1)

            attention = avg_windows.unsqueeze(1)
            attention = F.interpolate(attention, size=(32, 32), mode='bilinear', align_corners=False)
            amin = attention.amin(dim=(2, 3), keepdim=True)
            amax = attention.amax(dim=(2, 3), keepdim=True)
            attention = (attention - amin) / (amax - amin + 1e-8)
            return attention.squeeze(1)
        except Exception:
            return None

    def forward(self, x: torch.Tensor):
        self._last_stage_attention = None
        feats = self.backbone.forward_features(x)
        pooled, fmap, C = self._pool_and_fmap(feats)
        self._ensure_classifier(C, device=fmap.device)

        logits = self.classifier(pooled)
        probabilities = F.softmax(logits, dim=1)
        confidence = probabilities.max(dim=1).values
        predicted_class = probabilities.argmax(dim=1)
        cams = []
        for batch_ix, class_ix in enumerate(predicted_class.tolist()):
            cam = self._make_cam_32(fmap[batch_ix:batch_ix + 1], class_ix=class_ix)
            cams.append(cam)
        cam_32x32 = torch.cat(cams, dim=0)
        uncertainty_map = self._make_uncertainty_map(fmap)

        return {
            'global_features': pooled,
            'logits': logits,
            'probabilities': probabilities,
            'confidence': confidence,
            'features': fmap,
            'cam_32x32': cam_32x32,
            'uncertainty_map': uncertainty_map,
            'attention_map': self._make_attention_map_32(x.size(0)),
        }


__all__ = ["SwinGlobalAnalysis"]
