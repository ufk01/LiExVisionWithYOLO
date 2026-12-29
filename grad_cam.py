import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor, class_idx: int | None = None) -> torch.Tensor:
        """
        x: (1, C, H, W) tek görüntü tensörü
        returns: (H, W) normalize edilmiş [0, 1] ısı haritası
        """
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        try:
            x_in = x.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(x_in)
                if class_idx is None:
                    class_idx = int(logits.argmax(dim=1).item())
                score = logits[:, class_idx].sum()
                score.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM hook'lari aktivasyon veya gradyan yakalamadi.")

            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))

            cam = F.interpolate(
                cam,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

            cam = torch.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
            cam = cam - cam.min()
            max_val = cam.max()
            if max_val > 0:
                cam = cam / max_val
            return cam.cpu()
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)

    @staticmethod
    def compute_focus_ratio(
        cam: torch.Tensor,
        roi_mask: torch.Tensor | None = None,
        threshold: float = 0.5,
    ) -> dict[str, float]:
        """
        cam: (H, W) [0, 1]
        roi_mask: (H, W) bool/0-1 yuz/ifade bolgesi maskesi (None ise merkez 0.75x0.75 ROI)
        """
        h, w = cam.shape
        if roi_mask is None:
            y0, y1 = int(0.125 * h), int(0.875 * h)
            x0, x1 = int(0.125 * w), int(0.875 * w)
            mask = torch.zeros((h, w), dtype=torch.float32)
            mask[y0:y1, x0:x1] = 1.0
        else:
            mask = roi_mask.to(dtype=torch.float32, device=cam.device)

        total_energy = cam.sum().item() + 1e-8
        roi_energy = (cam * mask).sum().item()

        active = (cam >= threshold).to(dtype=torch.float32)
        active_area = active.sum().item() + 1e-8
        active_in_roi = (active * mask).sum().item()

        return {
            "roi_energy_ratio": roi_energy / total_energy,
            "active_in_roi_ratio": active_in_roi / active_area,
            "active_area_fraction": active.mean().item(),
        }

    def remove(self):
        for handle in (self._fwd_handle, self._bwd_handle):
            if handle is not None:
                handle.remove()
        self._fwd_handle = None
        self._bwd_handle = None