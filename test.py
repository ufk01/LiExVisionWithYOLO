import json
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import Dataset
from enums.config import GlobalValues
from grad_cam import GradCAM
from model import HybridLiExMiniXceptionNet, predict_with_tta


def compute_multiclass_ap(probs: np.ndarray, targets: np.ndarray, num_classes: int, idx_to_class: dict[int, str]):
    per_class_ap = {}
    aps = []
    for c in range(num_classes):
        name = idx_to_class.get(c, str(c))
        y_true = (targets == c).astype(np.int32)
        if y_true.sum() == 0:
            per_class_ap[name] = float("nan")
            continue
        order = np.argsort(-probs[:, c])
        y_true = y_true[order]
        tp = np.cumsum(y_true)
        fp = np.cumsum(1 - y_true)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / y_true.sum()
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
        per_class_ap[name] = round(ap * 100.0, 2)
        aps.append(ap)
    return (float(np.mean(aps)) if aps else 0.0), per_class_ap


def compute_classification_metrics(conf: np.ndarray, num_classes: int, idx_to_class: dict[int, str]) -> dict:
    per_class_f1 = {}
    per_class_recall = {}
    f1s, recalls = [], []

    for c in range(num_classes):
        name = idx_to_class.get(c, str(c))
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class_f1[name] = round(float(f1 * 100.0), 2)
        per_class_recall[name] = round(float(rec * 100.0), 2)
        if (tp + fn) > 0:
            recalls.append(rec)
            f1s.append(f1)

    total = max(1, int(conf.sum()))
    po = float(np.trace(conf)) / total
    pe = float(np.sum(conf.sum(axis=0) * conf.sum(axis=1))) / float(total * total)
    kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0

    class_to_idx = {v: k for k, v in idx_to_class.items()}
    sad_idx = class_to_idx.get("sad")
    neutral_idx = class_to_idx.get("neutral")
    sad_neutral_conf = None
    if sad_idx is not None and neutral_idx is not None and sad_idx < num_classes and neutral_idx < num_classes:
        sad_neutral_conf = {
            "sad_to_neutral": int(conf[sad_idx, neutral_idx]),
            "neutral_to_sad": int(conf[neutral_idx, sad_idx]),
        }

    return {
        "macro_f1_pct": round(float(np.mean(f1s) * 100.0), 2) if f1s else 0.0,
        "balanced_acc_pct": round(float(np.mean(recalls) * 100.0), 2) if recalls else 0.0,
        "cohens_kappa": round(float(kappa), 4),
        "per_class_f1_pct": per_class_f1,
        "per_class_recall_pct": per_class_recall,
        "sad_neutral_confusion": sad_neutral_conf,
    }


def estimate_macs_and_flops(model: nn.Module, input_shape: tuple[int, int, int, int], device: torch.device) -> dict:
    """Harici paket gerektirmeden Conv2d/Linear/Conv1d için yaklaşık MAC ve FLOPs (M) ölçer."""
    macs = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal macs
        x = inp[0]
        batch = x.shape[0]
        out_h, out_w = out.shape[2], out.shape[3]
        k_h, k_w = module.kernel_size
        in_per_group = module.in_channels // module.groups
        macs += batch * out_h * out_w * module.out_channels * in_per_group * k_h * k_w

    def conv1d_hook(module, inp, out):
        nonlocal macs
        x = inp[0]
        batch = x.shape[0]
        out_l = out.shape[2]
        k_l = module.kernel_size[0]
        in_per_group = module.in_channels // module.groups
        macs += batch * out_l * module.out_channels * in_per_group * k_l

    def linear_hook(module, inp, out):
        nonlocal macs
        batch = inp[0].shape[0]
        macs += batch * module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv1d_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    dummy = torch.zeros(input_shape, device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(dummy)
    if was_training:
        model.train()

    for h in hooks:
        h.remove()

    macs_m = macs / 1e6
    flops_m = (2.0 * macs) / 1e6
    return {
        "approx_macs_m": round(float(macs_m), 3),
        "approx_flops_m": round(float(flops_m), 3),
    }


def benchmark_latency(
    model: nn.Module,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    warmup: int = 15,
    runs: int = 100,
) -> dict:
    """Batch=1 forward hızını (ms ve FPS) ölçer."""
    dummy = torch.randn(input_shape, device=device)
    was_training = model.training
    model.eval()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

    if was_training:
        model.train()

    latency_ms = (elapsed_s / max(1, runs)) * 1000.0
    fps = runs / max(elapsed_s, 1e-9)
    return {
        "latency_ms_bs1": round(float(latency_ms), 3),
        "fps_bs1": round(float(fps), 2),
    }


class Test:
    def __init__(
        self,
        model_path: str,
        dataset_name: str,
        out_dir: str = "eval_outputs",
        use_tta: bool = True,
        channels: list[int] | None = None,
        save_gradcam: bool = True,
        gradcam_samples: int = 8,
        benchmark_runs: int = 100,
    ):
        self.model_path = model_path
        self.dataset_name = dataset_name.lower().strip()
        self.out_dir = out_dir
        self.use_tta = use_tta
        self.channels = channels or [24, 48, 96, 128]
        self.save_gradcam = bool(save_gradcam)
        self.gradcam_samples = int(gradcam_samples)
        self.benchmark_runs = int(benchmark_runs)
        self._run()

    def _export_gradcam_and_metrics(self, model: nn.Module, test_ds, device, idx_to_class: dict[int, str]) -> dict:
        cam_dir = os.path.join(self.out_dir, f"gradcam_{self.dataset_name}")
        os.makedirs(cam_dir, exist_ok=True)

        target_layer = model.stages[-1].eca
        cam_extractor = GradCAM(model, target_layer)

        model.eval()
        energies = []
        saved = 0

        num_classes = len(idx_to_class)
        per_class_quota = max(1, self.gradcam_samples // max(1, num_classes))
        saved_per_class = {c: 0 for c in range(num_classes)}
        saved_misclassified = 0
        misclass_quota = max(2, self.gradcam_samples // 2)

        for i in range(len(test_ds)):
            image, label = test_ds[i][0], test_ds[i][1]
            x = image.unsqueeze(0).to(device)

            with torch.enable_grad():
                heatmap = cam_extractor.generate(x)
                logits = model(x)
                pred_idx = int(logits.argmax(dim=1).item())

            hm_np = heatmap.detach().cpu().numpy() if torch.is_tensor(heatmap) else np.asarray(heatmap)
            high_focus_ratio = float((hm_np >= 0.5).mean())
            mean_energy = float(hm_np.mean())
            energies.append((high_focus_ratio, mean_energy))

            label_idx = int(label.item() if torch.is_tensor(label) else label)
            is_misclass = pred_idx != label_idx

            need_class = saved_per_class.get(label_idx, 0) < per_class_quota
            need_misclass = is_misclass and (saved_misclassified < misclass_quota)

            if self.save_gradcam and (need_class or need_misclass):
                true_name = idx_to_class.get(label_idx, str(label_idx))
                pred_name = idx_to_class.get(pred_idx, str(pred_idx))

                img_np = image.squeeze().detach().cpu().numpy()
                fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
                axes[0].imshow(img_np, cmap="gray")
                axes[0].set_title(f"Gerçek: {true_name}")
                axes[0].axis("off")

                axes[1].imshow(img_np, cmap="gray")
                axes[1].imshow(hm_np, cmap="jet", alpha=0.45)
                axes[1].set_title(f"Tahmin: {pred_name} (f={high_focus_ratio:.2f})")
                axes[1].axis("off")

                tag = "err" if is_misclass else "ok"
                plt.tight_layout()
                plt.savefig(os.path.join(cam_dir, f"sample_{i}_{tag}_gt_{true_name}_pred_{pred_name}.png"), dpi=180)
                plt.close(fig)

                saved += 1
                if need_class:
                    saved_per_class[label_idx] = saved_per_class.get(label_idx, 0) + 1
                if need_misclass:
                    saved_misclassified += 1

        cam_extractor.remove()
        return {
            "gradcam_saved_samples": saved,
            "gradcam_mean_energy": float(np.mean([e[1] for e in energies])) if energies else 0.0,
            "gradcam_high_focus_ratio": float(np.mean([e[0] for e in energies])) if energies else 0.0,
        }

    def _load_state_dict_safe(self, model: nn.Module, device: torch.device):
        try:
            state = torch.load(self.model_path, map_location=device, weights_only=True)
        except Exception:
            state = torch.load(self.model_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        model.load_state_dict(state)

    def _run(self):
        os.makedirs(self.out_dir, exist_ok=True)
        device = torch.device(GlobalValues.DEVICE.value)
        test_ds = Dataset(split=GlobalValues.TEST.value, dataset_name=self.dataset_name)
        test_dist = test_ds.get_distribution_summary(print_report=False)

        loader = DataLoader(
            test_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        labels_all = test_ds.get_labels()
        num_classes = max(labels_all) + 1 if labels_all else len(GlobalValues.emotion_to_idx())
        idx_to_class = (
            {v: k for k, v in GlobalValues.emotion_to_idx().items()}
            if hasattr(GlobalValues, "emotion_to_idx")
            else {i: str(i) for i in range(num_classes)}
        )

        model = HybridLiExMiniXceptionNet(in_channels=1, num_classes=num_classes, channels=self.channels).to(device)
        self._load_state_dict_safe(model, device)
        model.eval()

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

        sample_img, _ = test_ds[0]
        h, w = sample_img.shape[-2], sample_img.shape[-1]
        c_in = sample_img.shape[0] if sample_img.ndim == 3 else 1
        input_shape = (1, c_in, h, w)

        complexity = estimate_macs_and_flops(model, input_shape, device)
        speed = benchmark_latency(model, input_shape, device, warmup=15, runs=self.benchmark_runs)

        ce = nn.CrossEntropyLoss()
        total_loss = correct = total = 0
        conf = np.zeros((num_classes, num_classes), dtype=np.int64)
        all_probs, all_targets = [], []

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                logits = model(x)
                total_loss += ce(logits, y).item() * y.size(0)
                probs = predict_with_tta(model, x, use_flip_tta=self.use_tta)
                preds = probs.argmax(dim=-1)

                correct += preds.eq(y).sum().item()
                total += y.size(0)

                y_np = y.cpu().numpy()
                p_np = preds.cpu().numpy()
                for t, p in zip(y_np, p_np):
                    if 0 <= t < num_classes and 0 <= p < num_classes:
                        conf[t, p] += 1

                all_probs.append(probs.cpu().numpy())
                all_targets.append(y_np)

        probs_np = np.concatenate(all_probs, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        macro_ap, per_class_ap = compute_multiclass_ap(probs_np, targets_np, num_classes, idx_to_class)
        cls_metrics = compute_classification_metrics(conf, num_classes, idx_to_class)

        gradcam_stats = self._export_gradcam_and_metrics(model, test_ds, device, idx_to_class)

        summary = {
            "dataset": self.dataset_name,
            "model_path": self.model_path,
            "test_samples": int(total),
            "test_distribution": test_dist,
            "input_shape": list(input_shape),
            "device": str(device),
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "approx_fp32_size_mb": round(float(param_size_mb), 3),
            **complexity,
            **speed,
            "loss": round(total_loss / max(1, total), 4),
            "accuracy_pct": round(correct / max(1, total) * 100.0, 2),
            "macro_ap_pct": round(macro_ap * 100.0, 2),
            **cls_metrics,
            "per_class_ap_pct": per_class_ap,
            "confusion_matrix": conf.tolist(),
            "tta": self.use_tta,
            **gradcam_stats,
        }

        tta_tag = "tta" if self.use_tta else "no_tta"
        out_path = os.path.join(self.out_dir, f"metrics_{self.dataset_name}_{tta_tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))