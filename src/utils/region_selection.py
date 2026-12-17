import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionSelection(nn.Module):
    def __init__(self, num_regions=2, region_size=384, feature_dim=1024, img_size=512):
        super().__init__()
        self.num_regions = int(num_regions)
        self.region_size = int(region_size)
        self.img_size = int(img_size)

        # Fallback used only when final-stage Swin attention is unavailable.
        self.attention_conv = nn.Sequential(
            nn.Conv2d(feature_dim, 512, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Manuscript Equation 8: R = CAM + alpha * U + beta * A.
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.peak_window = 5

    @torch.no_grad()
    def _pick_peaks(self, att_1x1: torch.Tensor, K: int):
        _, _, Hf, Wf = att_1x1.shape
        scores = att_1x1.clone()
        peaks = []
        for _ in range(K):
            val, idx = scores.view(1, -1).max(dim=1)
            if val.item() <= 0.0:
                break
            flat = idx.item()
            fy = flat // Wf
            fx = flat % Wf
            peaks.append((int(fy), int(fx), float(val)))

            y1 = max(0, fy - self.peak_window)
            y2 = min(Hf, fy + self.peak_window + 1)
            x1 = max(0, fx - self.peak_window)
            x2 = min(Wf, fx + self.peak_window + 1)
            scores[:, :, y1:y2, x1:x2] = 0.0

        if not peaks:
            peaks.append((Hf // 2, Wf // 2, 1.0))
        return peaks

    @staticmethod
    def _normalize_map(value: torch.Tensor):
        amin = value.amin(dim=(-2, -1), keepdim=True)
        amax = value.amax(dim=(-2, -1), keepdim=True)
        return (value - amin) / (amax - amin + 1e-8)

    def forward(
        self,
        features: torch.Tensor,
        cam_32x32: torch.Tensor,
        original: torch.Tensor,
        run_zoom_mask: torch.Tensor=None,
        uncertainty_map: torch.Tensor=None,
        attention_map: torch.Tensor=None,
    ):
        B, C, Hf, Wf = features.shape
        Hi = Wi = self.img_size

        fallback_attention = self.attention_conv(features)
        cam_f = F.interpolate(cam_32x32.unsqueeze(1), size=(Hf, Wf), mode="bilinear", align_corners=False)
        cam_f = self._normalize_map(cam_f)

        if attention_map is not None:
            attention_f = F.interpolate(attention_map.unsqueeze(1), size=(Hf, Wf), mode="bilinear", align_corners=False)
        else:
            attention_f = fallback_attention
        attention_f = self._normalize_map(attention_f)

        if uncertainty_map is not None:
            uncertainty_f = F.interpolate(uncertainty_map, size=(Hf, Wf), mode="bilinear", align_corners=False)
            uncertainty_f = self._normalize_map(uncertainty_f)
        else:
            uncertainty_f = torch.zeros_like(cam_f)

        # Learnable manuscript Equation 8. Softplus keeps both weights positive.
        alpha = F.softplus(self.alpha)
        beta = F.softplus(self.beta)
        aggregate = cam_f + alpha * uncertainty_f + beta * attention_f
        aggregate = self._normalize_map(aggregate)

        sx = Wi / float(Wf)
        sy = Hi / float(Hf)

        all_regions = []
        all_coords = []

        for i in range(B):
            coords_img = []
            regs = []

            need_zoom = bool(run_zoom_mask[i].item()) if run_zoom_mask is not None else True

            if need_zoom:
                peaks = self._pick_peaks(aggregate[i:i+1], self.num_regions)
            else:
                peaks = [(Hf // 2, Wf // 2, 1.0)] * self.num_regions

            for (fy, fx, _) in peaks:
                cx = int(fx * sx)
                cy = int(fy * sy)

                half = self.region_size // 2
                x1 = max(0, cx - half)
                y1 = max(0, cy - half)
                x2 = min(Wi, cx + half)
                y2 = min(Hi, cy + half)

                if (x2 - x1) < self.region_size:
                    if x1 == 0:
                        x2 = min(Wi, self.region_size)
                    else:
                        x1 = max(0, Wi - self.region_size)
                if (y2 - y1) < self.region_size:
                    if y1 == 0:
                        y2 = min(Hi, self.region_size)
                    else:
                        y1 = max(0, Hi - self.region_size)

                crop = original[i:i+1, :, y1:y2, x1:x2]
                if crop.shape[-1] != self.region_size or crop.shape[-2] != self.region_size:
                    crop = F.interpolate(crop, size=(self.region_size, self.region_size),
                                         mode="bilinear", align_corners=False)

                regs.append(crop)
                coords_img.append([int(x1), int(y1), int(x2), int(y2)])

            regs = torch.cat(regs, dim=0)
            all_regions.append(regs)
            all_coords.append(coords_img)

        regions = torch.cat(all_regions, dim=0) if len(all_regions) > 0 else original.new_zeros(0, 3, self.region_size, self.region_size)

        return {
            "regions": regions,
            "coordinates": all_coords,
            "attention_map": aggregate,
            "alpha": alpha.detach(),
            "beta": beta.detach(),
        }


__all__ = ["RegionSelection"]
