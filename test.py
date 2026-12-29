import csv
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import Dataset
from enums.config import GlobalValues
from grad_cam import GradCAM
from model import HybridLiExMiniXceptionNet, predict_with_tta
from train import (
    LABEL_SETS,
    compute_conf_metrics,
    compute_multiclass_ap,
    filter_dataset_for_label_set,
)


def estimate_macs_and_flops(
    model: nn.Module, input_shape: tuple[int, int, int, int], device: torch.device
) -> dict:
    macs = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal macs
        batch = inp[0].shape[0]
        out_h, out_w = out.shape[2], out.shape[3]
        k_h, k_w = module.kernel_size
        in_per_group = module.in_channels // module.groups
        macs += batch * out_h * out_w * module.out_channels * in_per_group * k_h * k_w

    def conv1d_hook(module, inp, out):
        nonlocal macs
        batch = inp[0].shape[0]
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
    model.train(was_training)

    for h in hooks:
        h.remove()

    macs_m = macs / 1e6
    return {
        "approx_macs_m": round(float(macs_m), 3),
        "approx_flops_m": round(float(2.0 * macs_m), 3),
    }


def benchmark_latency(
    model: nn.Module,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    warmup: int = 15,
    runs: int = 100,
) -> dict:
    dummy = torch.randn(input_shape, device=device)
    was_training = model.training
    model.eval()

    with torch.inference_mode():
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

    model.train(was_training)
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
        use_eca: bool | None = None,
        use_spatial: bool | None = None,
        use_dual_pool: bool | None = None,
        drop_path: float | None = None,
        label_set: str | None = None,
        run_tag: str | None = None,
    ):
        self.model_path = model_path
        self.dataset_name = str(dataset_name).lower().strip()
        self.base_out_dir = out_dir
        self.use_tta = bool(use_tta)
        self.save_gradcam = bool(save_gradcam)
        self.gradcam_samples = int(gradcam_samples)
        self.benchmark_runs = int(benchmark_runs)

        sidecar_meta = self._load_sidecar_metrics()
        sidecar_ablation = sidecar_meta.get("ablation") if isinstance(sidecar_meta.get("ablation"), dict) else {}

        self.channels = (
            list(channels)
            if channels is not None
            else (list(sidecar_meta["channels"]) if isinstance(sidecar_meta.get("channels"), list) else [24, 48, 96, 128])
        )
        self.use_eca = bool(sidecar_ablation.get("use_eca", True)) if use_eca is None else bool(use_eca)
        self.use_spatial = (
            bool(sidecar_ablation.get("use_spatial", True)) if use_spatial is None else bool(use_spatial)
        )
        self.use_dual_pool = (
            bool(sidecar_ablation.get("use_dual_pool", True)) if use_dual_pool is None else bool(use_dual_pool)
        )
        self.drop_path = (
            float(sidecar_ablation.get("drop_path", 0.0)) if drop_path is None else float(drop_path)
        )

        resolved_tag = run_tag if run_tag is not None else sidecar_meta.get("run_tag")
        self.run_tag = str(resolved_tag).strip() if resolved_tag else None

        resolved_label_set = label_set or sidecar_meta.get("label_set") or "7cls"
        self.label_set = str(resolved_label_set).lower().strip()
        if self.label_set not in LABEL_SETS:
            raise ValueError(f"Unsupported label_set: '{self.label_set}'.")

        tag_folder = self.run_tag if self.run_tag else "default"
        self.out_dir = os.path.join(self.base_out_dir, self.dataset_name, self.label_set, tag_folder)
        self._run()

    def _load_sidecar_metrics(self) -> dict:
        meta_path = os.path.splitext(self.model_path)[0] + "_metrics.json"
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _export_gradcam_and_metrics(
        self, model: nn.Module, test_ds, device, idx_to_class: dict[int, str]
    ) -> dict:
        tag_part = f"_{self.run_tag}" if self.run_tag else ""
        cam_dir = os.path.join(self.out_dir, f"gradcam_{self.dataset_name}_{self.label_set}{tag_part}")
        os.makedirs(cam_dir, exist_ok=True)

        target_layer = getattr(model.stages[-1], "eca", None)
        if isinstance(target_layer, nn.Identity) or target_layer is None:
            target_layer = model.stages[-1].conv2.bn

        model.eval()
        energies = []
        saved = 0

        num_classes = len(idx_to_class)
        per_class_quota = max(1, self.gradcam_samples // max(1, num_classes))
        saved_per_class = {c: 0 for c in range(num_classes)}
        saved_misclassified = 0
        misclass_quota = max(2, self.gradcam_samples // 2)

        with GradCAM(model, target_layer) as cam_extractor:
            for i in range(len(test_ds)):
                image, label = test_ds[i][0], test_ds[i][1]
                x = image.unsqueeze(0).to(device)

                heatmap = cam_extractor.generate(x)
                probs = predict_with_tta(model, x, use_flip_tta=self.use_tta)
                pred_idx = int(probs.argmax(dim=1).item())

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
                    plt.savefig(
                        os.path.join(cam_dir, f"sample_{i}_{tag}_gt_{true_name}_pred_{pred_name}.png"),
                        dpi=180,
                    )
                    plt.close(fig)

                    saved += 1
                    if need_class:
                        saved_per_class[label_idx] = saved_per_class.get(label_idx, 0) + 1
                    if need_misclass:
                        saved_misclassified += 1

        return {
            "gradcam_saved_samples": saved,
            "gradcam_mean_energy": round(float(np.mean([e[1] for e in energies])), 6) if energies else 0.0,
            "gradcam_high_focus_ratio": round(float(np.mean([e[0] for e in energies])), 6) if energies else 0.0,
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
        use_cuda = device.type == "cuda"
        num_workers = 0

        raw_test_ds = Dataset(split=GlobalValues.TEST.value, dataset_name=self.dataset_name)
        if len(raw_test_ds) == 0:
            raise ValueError(f"Test veri kümesi boş: dataset={self.dataset_name}")

        test_ds, _, idx_to_class, old_to_new, test_dist = filter_dataset_for_label_set(
            raw_test_ds, self.label_set
        )
        num_classes = len(idx_to_class)

        loader = DataLoader(
            test_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_cuda,
        )

        model = HybridLiExMiniXceptionNet(
            in_channels=1,
            num_classes=num_classes,
            channels=self.channels,
            use_eca=self.use_eca,
            use_spatial=self.use_spatial,
            use_dual_pool=self.use_dual_pool,
            drop_path=self.drop_path,
        ).to(device)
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
        all_probs, all_targets = [], []

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
                logits = model(x)
                total_loss += ce(logits, y).item() * y.size(0)
                probs = predict_with_tta(model, x, use_flip_tta=self.use_tta)
                preds = probs.argmax(dim=-1)

                correct += preds.eq(y).sum().item()
                total += y.size(0)
                all_probs.append(probs.cpu().numpy())
                all_targets.append(y.cpu().numpy())

        probs_np = np.concatenate(all_probs, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        preds_np = probs_np.argmax(axis=1)

        macro_ap, per_class_ap = compute_multiclass_ap(probs_np, targets_np, num_classes, idx_to_class)
        conf, macro_f1, balanced_acc, per_class_f1, per_class_recall = compute_conf_metrics(
            preds_np, targets_np, num_classes, idx_to_class
        )

        total_cm = max(1, int(conf.sum()))
        po = float(np.trace(conf)) / total_cm
        pe = float(np.sum(conf.sum(axis=0) * conf.sum(axis=1))) / float(total_cm * total_cm)
        kappa = (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0

        class_to_idx = {v: k for k, v in idx_to_class.items()}
        sad_idx = class_to_idx.get("sad")
        neutral_idx = class_to_idx.get("neutral")
        sad_neutral_conf = (
            {
                "sad_to_neutral": int(conf[sad_idx, neutral_idx]),
                "neutral_to_sad": int(conf[neutral_idx, sad_idx]),
            }
            if sad_idx is not None and neutral_idx is not None
            else None
        )

        gradcam_stats = self._export_gradcam_and_metrics(model, test_ds, device, idx_to_class)

        summary = {
            "dataset": self.dataset_name,
            "label_set": self.label_set,
            "run_tag": self.run_tag,
            "classes": [idx_to_class[i] for i in range(num_classes)],
            "excluded_classes": sorted(
                set(GlobalValues.emotion_classes()) - set(idx_to_class.values())
            ),
            "label_remap": {str(k): int(v) for k, v in old_to_new.items()},
            "model_path": self.model_path,
            "channels": self.channels,
            "ablation": {
                "use_eca": self.use_eca,
                "use_spatial": self.use_spatial,
                "use_dual_pool": self.use_dual_pool,
                "drop_path": self.drop_path,
            },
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
            "macro_f1_pct": round(macro_f1 * 100.0, 2),
            "balanced_acc_pct": round(balanced_acc * 100.0, 2),
            "cohens_kappa": round(float(kappa), 4),
            "per_class_f1_pct": per_class_f1,
            "per_class_recall_pct": per_class_recall,
            "sad_neutral_confusion": sad_neutral_conf,
            "per_class_ap_pct": per_class_ap,
            "confusion_matrix": conf.tolist(),
            "tta": self.use_tta,
            **gradcam_stats,
        }

        tta_tag = "tta" if self.use_tta else "no_tta"
        tag_part = f"_{self.run_tag}" if self.run_tag else ""
        out_path = os.path.join(self.out_dir, f"metrics_{self.dataset_name}_{self.label_set}{tag_part}_{tta_tag}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def compare_7cls_vs_4cls(
    dataset_name: str,
    metrics_7cls_path: str,
    metrics_4cls_path: str,
    out_dir: str = "eval_outputs",
) -> dict:
    """7-class ve 4-class test metriklerini yan yana JSON ve CSV olarak kaydeder."""
    with open(metrics_7cls_path, "r", encoding="utf-8") as f:
        m7 = json.load(f)
    with open(metrics_4cls_path, "r", encoding="utf-8") as f:
        m4 = json.load(f)

    keys = [
        "accuracy_pct",
        "balanced_acc_pct",
        "macro_f1_pct",
        "macro_ap_pct",
        "cohens_kappa",
        "loss",
        "latency_ms_bs1",
        "fps_bs1",
    ]
    rows = []
    comparison = {}
    for k in keys:
        v7 = m7.get(k)
        v4 = m4.get(k)
        delta = round(float(v4) - float(v7), 4) if (v7 is not None and v4 is not None) else None
        comparison[k] = {"7cls": v7, "4cls": v4, "delta_4cls_minus_7cls": delta}
        rows.append({"metric": k, "7cls": v7, "4cls": v4, "delta_4cls_minus_7cls": delta})

    target_dir = os.path.join(out_dir, dataset_name, "ablation_7_vs_4")
    os.makedirs(target_dir, exist_ok=True)

    json_out = os.path.join(target_dir, f"compare_{dataset_name}_7cls_vs_4cls.json")
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "classes_7cls": m7.get("classes"),
                "classes_4cls": m4.get("classes"),
                "excluded_in_4cls": m4.get("excluded_classes"),
                "metrics": comparison,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    csv_out = os.path.join(target_dir, f"compare_{dataset_name}_7cls_vs_4cls.csv")
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "7cls", "4cls", "delta_4cls_minus_7cls"])
        writer.writeheader()
        writer.writerows(rows)

    return {"json": json_out, "csv": csv_out, "metrics": comparison}


def compare_module_ablations(
    dataset_name: str,
    label_set: str,
    metrics_paths_by_variant: dict[str, str],
    out_dir: str = "eval_outputs",
) -> dict:
    """Mimari ablasyon varyantlarının test metriklerini tek CSV ve JSON özetinde birleştirir."""
    rows: list[dict] = []
    payload: dict[str, dict] = {}
    cols = [
        "variant",
        "use_eca",
        "use_spatial",
        "use_dual_pool",
        "total_params",
        "approx_macs_m",
        "latency_ms_bs1",
        "fps_bs1",
        "accuracy_pct",
        "balanced_acc_pct",
        "macro_f1_pct",
        "macro_ap_pct",
        "cohens_kappa",
        "gradcam_high_focus_ratio",
    ]

    for variant, path in metrics_paths_by_variant.items():
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
        payload[variant] = m
        ab = m.get("ablation") or {}
        rows.append(
            {
                "variant": variant,
                "use_eca": ab.get("use_eca"),
                "use_spatial": ab.get("use_spatial"),
                "use_dual_pool": ab.get("use_dual_pool"),
                "total_params": m.get("total_params"),
                "approx_macs_m": m.get("approx_macs_m"),
                "latency_ms_bs1": m.get("latency_ms_bs1"),
                "fps_bs1": m.get("fps_bs1"),
                "accuracy_pct": m.get("accuracy_pct"),
                "balanced_acc_pct": m.get("balanced_acc_pct"),
                "macro_f1_pct": m.get("macro_f1_pct"),
                "macro_ap_pct": m.get("macro_ap_pct"),
                "cohens_kappa": m.get("cohens_kappa"),
                "gradcam_high_focus_ratio": m.get("gradcam_high_focus_ratio"),
            }
        )

    target_dir = os.path.join(out_dir, dataset_name, label_set, "module_ablation_test")
    os.makedirs(target_dir, exist_ok=True)
    json_out = os.path.join(target_dir, f"module_ablation_test_{dataset_name}_{label_set}.json")
    csv_out = os.path.join(target_dir, f"module_ablation_test_{dataset_name}_{label_set}.csv")

    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    return {"json": json_out, "csv": csv_out}


def evaluate_ck_cv_manifest(
    manifest_path: str | Path,
    channels: list[int] | None = None,
    use_tta: bool = True,
    save_gradcam: bool = False,
    out_dir: str | Path = "eval_outputs/ck_cv",
) -> dict:
    """CK+ K-fold manifestindeki fold checkpoint'lerini test eder ve ortalama ± std özetler."""
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    label_set = str(manifest.get("label_set") or "4cls").lower().strip()
    variants = manifest.get("variants") or {}

    out_path = Path(out_dir)
    folds_root = out_path / "folds"
    folds_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    summary_json: dict[str, dict] = {}
    tta_tag = "tta" if use_tta else "no_tta"

    for variant, entries in variants.items():
        accs, f1s, bals, aps, kappas = [], [], [], [], []
        evaluated = []

        for item in entries:
            fold = int(item["fold"])
            ckpt = str(item["checkpoint"])
            run_tag = f"{variant}_fold{fold}"

            # Sidecar metrics varsa ablasyon bayraklarını oradan okur
            sidecar_path = Path(ckpt).with_suffix("")
            sidecar_file = Path(f"{sidecar_path}_metrics.json")
            sidecar = json.loads(sidecar_file.read_text(encoding="utf-8")) if sidecar_file.exists() else {}
            ab = sidecar.get("ablation") or {}

            Test(
                model_path=ckpt,
                dataset_name="ck",
                out_dir=str(folds_root),
                use_tta=use_tta,
                channels=channels or sidecar.get("channels"),
                save_gradcam=save_gradcam,
                use_eca=ab.get("use_eca"),
                use_spatial=ab.get("use_spatial"),
                use_dual_pool=ab.get("use_dual_pool"),
                drop_path=ab.get("drop_path"),
                label_set=label_set,
                run_tag=run_tag,
            )

            m_file = (
                folds_root
                / "ck"
                / label_set
                / run_tag
                / f"metrics_ck_{label_set}_{run_tag}_{tta_tag}.json"
            )
            m = json.loads(m_file.read_text(encoding="utf-8")) if m_file.exists() else {}

            acc = float(m.get("accuracy_pct", 0.0))
            f1 = float(m.get("macro_f1_pct", 0.0))
            bal = float(m.get("balanced_acc_pct", 0.0))
            ap = float(m.get("macro_ap_pct", 0.0))
            kap = float(m.get("cohens_kappa", 0.0))

            accs.append(acc)
            f1s.append(f1)
            bals.append(bal)
            aps.append(ap)
            kappas.append(kap)
            evaluated.append(
                {
                    "fold": fold,
                    "checkpoint": ckpt,
                    "metrics_json": str(m_file),
                    "accuracy_pct": acc,
                    "balanced_acc_pct": bal,
                    "macro_f1_pct": f1,
                    "macro_ap_pct": ap,
                    "cohens_kappa": kap,
                }
            )

        row = {
            "variant": variant,
            "label_set": label_set,
            "n_folds": len(evaluated),
            "acc_mean": round(float(np.mean(accs)), 2) if accs else 0.0,
            "acc_std": round(float(np.std(accs)), 2) if accs else 0.0,
            "bal_acc_mean": round(float(np.mean(bals)), 2) if bals else 0.0,
            "bal_acc_std": round(float(np.std(bals)), 2) if bals else 0.0,
            "macro_f1_mean": round(float(np.mean(f1s)), 2) if f1s else 0.0,
            "macro_f1_std": round(float(np.std(f1s)), 2) if f1s else 0.0,
            "macro_ap_mean": round(float(np.mean(aps)), 2) if aps else 0.0,
            "macro_ap_std": round(float(np.std(aps)), 2) if aps else 0.0,
            "kappa_mean": round(float(np.mean(kappas)), 4) if kappas else 0.0,
            "kappa_std": round(float(np.std(kappas)), 4) if kappas else 0.0,
        }
        summary_rows.append(row)
        summary_json[variant] = {"summary": row, "folds": evaluated}

    csv_out = out_path / f"ck_cv_test_summary_{label_set}.csv"
    if summary_rows:
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    json_out = out_path / f"ck_cv_test_summary_{label_set}.json"
    json_out.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"csv": str(csv_out), "json": str(json_out), "summary": summary_json}