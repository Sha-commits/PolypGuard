import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from src.utils.region_selection import RegionSelection
    from src.models.zoomNext import ZoomNextLocalAnalysis
    from src.models.swinTransformer import SwinGlobalAnalysis
except ModuleNotFoundError:
    from utils.region_selection import RegionSelection
    from models.zoomNext import ZoomNextLocalAnalysis
    from models.swinTransformer import SwinGlobalAnalysis


class ZoomNextDECAM(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        img_size: int = 512,
        num_regions: int = 2,
        region_size: int = 384,
        pretrained: bool = True,
        global_pretrained: bool = True,
        zoom_entropy_threshold: float = 0.265, 
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.num_regions = num_regions
        self.region_size = region_size
        self.zoom_entropy_threshold = zoom_entropy_threshold

        self.global_model = SwinGlobalAnalysis(
            num_classes=num_classes,
            img_size=img_size,
            pretrained=global_pretrained,
        )

        self.global_model.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

        self.region_selector = RegionSelection(
            num_regions=num_regions,
            region_size=region_size,
            feature_dim=1024,
            img_size=img_size,
        )

        self.zoomnext_local = ZoomNextLocalAnalysis(
            num_classes=num_classes,
            input_channels=3,
            local_size=region_size,
            pretrained=pretrained,
        )
        self.zoomnext_local.zoom_entropy_threshold = self.zoom_entropy_threshold

    def forward(
        self,
        images: torch.Tensor,
        debug: bool = False,
        force_zoom: bool = False,
    ):
        device = images.device
        B = images.size(0)

        feats = self.global_model.backbone.forward_features(images)
        pooled, fmap, C = self.global_model._pool_and_fmap(feats)
        self.global_model._ensure_classifier(C, device=pooled.device)

        global_logits = self.global_model.classifier(pooled)
        global_probs  = F.softmax(global_logits, dim=1)
        global_conf, global_pred = global_probs.max(dim=1)

        predicted_classes = global_probs.argmax(dim=1)
        cam_parts = []
        for batch_ix, class_ix in enumerate(predicted_classes.tolist()):
            cam_parts.append(
                self.global_model._make_cam_32(
                    fmap[batch_ix:batch_ix + 1],
                    class_ix=class_ix,
                )
            )
        cam_32x32 = torch.cat(cam_parts, dim=0)
        uncertainty_map = self.global_model._make_uncertainty_map(fmap)
        attention_map = self.global_model._make_attention_map_32(B)

        entropy = -(global_probs * torch.log(global_probs + 1e-8)).sum(dim=1)
        unc_mean = uncertainty_map.mean(dim=(1, 2, 3))

        # Manuscript Equation 22.
        combined_score = 0.7 * entropy + 0.3 * unc_mean
        threshold = getattr(self.zoomnext_local, "zoom_entropy_threshold", self.zoom_entropy_threshold)
        run_zoom_mask = combined_score > threshold
        if force_zoom:
            run_zoom_mask = torch.ones_like(run_zoom_mask, dtype=torch.bool)

        K = self.num_regions

        rs = self.region_selector(
            features=fmap,
            cam_32x32=cam_32x32,
            original=images,
            run_zoom_mask=run_zoom_mask,
            uncertainty_map=uncertainty_map,
            attention_map=attention_map,
        )
        regions = rs["regions"]

        local_mean_logits = torch.zeros(
            B, self.num_classes, device=device, dtype=global_logits.dtype
        )
        local_mean_probs = torch.full(
            (B, self.num_classes), float('nan'), device=device, dtype=global_probs.dtype
        )
        local_conf = torch.full(
            (B,), float('nan'), device=device, dtype=global_conf.dtype
        )
        local_pred        = torch.full((B,), -1, dtype=torch.long, device=device)

        idx = torch.nonzero(run_zoom_mask).flatten()
        if idx.numel() > 0:
            chunks = []
            for i in idx.tolist():
                s = i * K
                e = min((i + 1) * K, regions.shape[0])
                chunks.append(regions[s:e])
            zoom_regions = torch.cat(chunks, dim=0)

            local_output = self.zoomnext_local(zoom_regions)
            local_logits = local_output["local_logits"]
            local_probs  = local_output["local_probs"]

            total_regions = local_logits.shape[0]
            valid_K = max(1, total_regions // max(idx.numel(), 1))

            if total_regions != idx.numel() * valid_K:
                print(
                    f"[WARN] Region batch mismatch: logits={local_logits.shape}, "
                    f"zoom_images={idx.numel()}, regions_per_image={K}"
                )

            try:
                mean_logits = local_logits.reshape(idx.numel(), valid_K, self.num_classes).mean(dim=1)
                mean_probs  = local_probs.reshape(idx.numel(), valid_K, self.num_classes).mean(dim=1)
            except RuntimeError:
                trim_size = idx.numel() * valid_K
                mean_logits = local_logits[:trim_size].reshape(idx.numel(), valid_K, self.num_classes).mean(dim=1)
                mean_probs  = local_probs[:trim_size].reshape(idx.numel(), valid_K, self.num_classes).mean(dim=1)

            local_mean_logits[idx] = mean_logits.to(dtype=local_mean_logits.dtype)
            local_mean_probs[idx] = mean_probs.to(dtype=local_mean_probs.dtype)
            lc, lp = mean_probs.max(dim=1)
            local_conf[idx] = lc.to(dtype=local_conf.dtype)
            local_pred[idx] = lp

        final_logits = global_logits.clone()

        # Manuscript Equation 14:
        # y_final = argmax(alpha * global_logit + (1-alpha) * mean(local_logits)).
        if idx.numel() > 0:
            zoom_conf = local_conf[run_zoom_mask]
            swin_conf = global_conf[run_zoom_mask]
            alpha = swin_conf / (swin_conf + zoom_conf + 1e-8)
            alpha = alpha.unsqueeze(1)
            mean_local_logits = local_mean_logits[run_zoom_mask]
            fused_logits = (
                alpha * global_logits[run_zoom_mask]
                + (1.0 - alpha) * mean_local_logits
            )
            final_logits[run_zoom_mask] = fused_logits.to(dtype=final_logits.dtype)

        final_probs = F.softmax(final_logits, dim=1)
        final_conf, final_pred = final_probs.max(dim=1)

        return {
            "logits_global": global_logits,
            "logits_final":  final_logits,

            "global_prediction":  global_pred.detach(),
            "global_confidence":  global_conf.detach(),
            "global_probs":       global_probs.detach(),

            "zoom_prediction":    local_pred.detach(),
            "zoom_confidence":    local_conf.detach(),
            "zoom_probs":         local_mean_probs.detach(),

            "final_prediction":   final_pred.detach(),
            "final_confidence":   final_conf.detach(),

            "zoom_applied":       run_zoom_mask.detach(),
            "combined_uncertainty_score": combined_score.detach(),
            "attention_map":      rs.get("attention_map", attention_map),
            "coordinates":        rs.get("coordinates", None),
        }
