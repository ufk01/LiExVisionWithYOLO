import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import Dataset
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet, build_scheduler, predict_with_tta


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


def compute_conf_metrics(preds: np.ndarray, targets: np.ndarray, num_classes: int, idx_to_class: dict[int, str]):
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets, preds):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            conf[t, p] += 1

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

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    balanced_acc = float(np.mean(recalls)) if recalls else 0.0
    return conf, macro_f1, balanced_acc, per_class_f1, per_class_recall


def compute_class_weights_from_labels(labels: list[int], num_classes: int, device: torch.device, power: float = 0.5):
    counts = np.zeros(num_classes, dtype=np.float32)
    for y_idx in labels:
        if 0 <= y_idx < num_classes:
            counts[y_idx] += 1.0
    weights = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** power, 1.0)
    weights = np.clip(weights, 0.5, 3.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_sampler_weights(dataset: Dataset, sampler_mode: str, clamp_ratio: float | None = 4.0) -> torch.Tensor | None:
    mode = (sampler_mode or "none").lower().strip()
    if mode == "none":
        return None
    if mode in ("inverse_class", "source_balanced"):
        return dataset.get_sample_weights(mode=mode, clamp_ratio=clamp_ratio)
    if mode == "hybrid_balanced":
        w_cls = dataset.get_sample_weights(mode="inverse_class", clamp_ratio=clamp_ratio)
        w_src = dataset.get_sample_weights(mode="source_balanced", clamp_ratio=clamp_ratio)
        if len(w_cls) == 0 or len(w_src) == 0:
            return None
        w = torch.sqrt(w_cls * w_src)
        w = w / w.mean()
        return w
    raise ValueError(f"Unsupported sampler_mode: '{sampler_mode}'.")


class Train:
    def __init__(
        self,
        dataset_name=GlobalValues.FER_2013.value if hasattr(GlobalValues, "FER_2013") else "fer2013",
        epochs: int | None = None,
        use_class_weights: bool = True,
        use_tta_val: bool = True,
        channels: list[int] | None = None,
        sampler_mode: str | None = None,
        sampler_clamp_ratio: float = 4.0,
        loss_weight_power: float = 0.5,
        label_smoothing: float = 0.05,
    ):
        self.dataset_name = str(dataset_name).lower().strip()
        self.epochs = int(epochs or GlobalValues.EPOCHS.value)
        self.use_class_weights = use_class_weights
        self.use_tta_val = use_tta_val
        self.channels = channels or [24, 48, 96, 128]
        self.sampler_clamp_ratio = sampler_clamp_ratio
        self.loss_weight_power = loss_weight_power
        self.label_smoothing = label_smoothing

        if sampler_mode is None:
            if self.dataset_name == "ck":
                self.sampler_mode = "inverse_class"
            elif self.dataset_name == "all":
                self.sampler_mode = "hybrid_balanced"
            else:
                self.sampler_mode = "none"
        else:
            self.sampler_mode = str(sampler_mode).lower().strip()

        self._train_model()

    def _save_path(self) -> str:
        base = getattr(GlobalValues, "SAVE_PATH", None)
        base_save = base.value if base is not None else "checkpoints/best_model.pth"
        root, ext = os.path.splitext(base_save)
        return f"{root}_{self.dataset_name}{ext or '.pth'}"

    def _train_model(self):
        device = torch.device(GlobalValues.DEVICE.value)
        train_ds = Dataset(split=GlobalValues.TRAIN.value, dataset_name=self.dataset_name)
        val_ds = Dataset(split=GlobalValues.VALID.value, dataset_name=self.dataset_name)

        train_dist = train_ds.get_distribution_summary(print_report=True)
        val_dist = val_ds.get_distribution_summary(print_report=True)

        labels_all = train_ds.get_labels()
        num_classes = max(labels_all) + 1 if labels_all else len(GlobalValues.emotion_to_idx())
        idx_to_class = (
            {v: k for k, v in GlobalValues.emotion_to_idx().items()}
            if hasattr(GlobalValues, "emotion_to_idx")
            else {i: str(i) for i in range(num_classes)}
        )

        sample_weights = build_sampler_weights(train_ds, self.sampler_mode, clamp_ratio=self.sampler_clamp_ratio)
        if sample_weights is not None and len(sample_weights) > 0:
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(train_ds),
                replacement=True,
            )
            shuffle = False
            print(f"[{self.dataset_name}] WeightedRandomSampler active (mode={self.sampler_mode}).", flush=True)
        else:
            sampler = None
            shuffle = True

        train_loader = DataLoader(
            train_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=2,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        model = HybridLiExMiniXceptionNet(
            in_channels=1,
            num_classes=num_classes,
            channels=self.channels,
            dropout=0.4,
        ).to(device)

        weight = (
            compute_class_weights_from_labels(labels_all, num_classes, device, power=self.loss_weight_power)
            if self.use_class_weights
            else None
        )
        criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        val_ce = nn.CrossEntropyLoss()

        wd = GlobalValues.WEIGHT_DECAY.value if hasattr(GlobalValues, "WEIGHT_DECAY") else 1e-2
        optimizer = optim.AdamW(model.parameters(), lr=GlobalValues.LEARNING_RATE.value, weight_decay=wd)
        scheduler = build_scheduler(optimizer, epochs=self.epochs, warmup_epochs=3)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        save_path = self._save_path()
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        best_score = -1.0
        history = []

        for epoch in range(self.epochs):
            model.train()
            tr_loss = tr_correct = tr_total = 0

            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

                tr_loss += loss.item() * y.size(0)
                tr_correct += logits.argmax(1).eq(y).sum().item()
                tr_total += y.size(0)

            scheduler.step()

            model.eval()
            va_loss = va_correct = va_total = 0
            probs_list, targets_list = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    logits = model(x)
                    va_loss += val_ce(logits, y).item() * y.size(0)

                    probs = predict_with_tta(model, x, use_flip_tta=self.use_tta_val).cpu().numpy()
                    preds = probs.argmax(axis=1)
                    y_np = y.cpu().numpy()
                    va_correct += (preds == y_np).sum()
                    va_total += len(y_np)
                    probs_list.append(probs)
                    targets_list.append(y_np)

            probs_np = np.concatenate(probs_list, axis=0)
            targets_np = np.concatenate(targets_list, axis=0)
            preds_np = probs_np.argmax(axis=1)

            val_loss = va_loss / max(1, va_total)
            val_acc = va_correct / max(1, va_total)
            macro_ap, per_class_ap = compute_multiclass_ap(probs_np, targets_np, num_classes, idx_to_class)
            conf, macro_f1, balanced_acc, per_class_f1, per_class_recall = compute_conf_metrics(
                preds_np, targets_np, num_classes, idx_to_class
            )

            # CK+ gibi dengesiz setlerde Macro-F1 ve Balanced Acc ile seçim
            score = 0.20 * val_acc + 0.35 * macro_f1 + 0.25 * balanced_acc + 0.20 * macro_ap

            rec = {
                "epoch": epoch + 1,
                "train_loss": round(tr_loss / max(1, tr_total), 4),
                "train_acc_pct": round(tr_correct / max(1, tr_total) * 100.0, 2),
                "val_loss": round(val_loss, 4),
                "val_acc_pct": round(val_acc * 100.0, 2),
                "val_balanced_acc_pct": round(balanced_acc * 100.0, 2),
                "val_macro_f1_pct": round(macro_f1 * 100.0, 2),
                "val_macro_ap_pct": round(macro_ap * 100.0, 2),
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(rec)

            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), save_path)
                metrics = {
                    "dataset": self.dataset_name,
                    "best_epoch": epoch + 1,
                    "best_selection_score": round(float(score), 5),
                    "best_val_loss": rec["val_loss"],
                    "best_val_acc_pct": rec["val_acc_pct"],
                    "best_val_balanced_acc_pct": rec["val_balanced_acc_pct"],
                    "best_val_macro_f1_pct": rec["val_macro_f1_pct"],
                    "best_val_macro_ap_pct": rec["val_macro_ap_pct"],
                    "sampling_config": {
                        "sampler_mode": self.sampler_mode,
                        "sampler_clamp_ratio": self.sampler_clamp_ratio,
                        "use_class_weights": self.use_class_weights,
                        "loss_weight_power": self.loss_weight_power,
                        "label_smoothing": self.label_smoothing,
                    },
                    "train_distribution": train_dist,
                    "val_distribution": val_dist,
                    "per_class_ap_pct": per_class_ap,
                    "per_class_f1_pct": per_class_f1,
                    "per_class_recall_pct": per_class_recall,
                    "confusion_matrix": conf.tolist(),
                }
                with open(os.path.splitext(save_path)[0] + "_metrics.json", "w", encoding="utf-8") as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2)

            print(
                f"[{self.dataset_name}] Ep {epoch+1}/{self.epochs} | "
                f"TrLoss: {rec['train_loss']:.4f} | TrAcc: {rec['train_acc_pct']:.2f}% | "
                f"VaLoss: {rec['val_loss']:.4f} | VaAcc: {rec['val_acc_pct']:.2f}% | "
                f"BalAcc: {rec['val_balanced_acc_pct']:.2f}% | F1: {rec['val_macro_f1_pct']:.2f}% | "
                f"AP: {rec['val_macro_ap_pct']:.2f}%",
                flush=True,
            )

        with open(os.path.splitext(save_path)[0] + "_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)