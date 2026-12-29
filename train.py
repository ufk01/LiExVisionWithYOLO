import copy
import csv
import json
import math
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from dataset import Dataset
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet, build_scheduler, predict_with_tta


LABEL_SETS: dict[str, tuple[str, ...]] = {
    "7cls": ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"),
    # Kullanıcının belirttiği 4-sınıf ablasyonu: angry, disgust, fear çıkarılır
    "4cls": ("happy", "neutral", "sad", "surprise"),
}

MODULE_ABLATIONS: dict[str, dict[str, object]] = {
    "full": {"use_eca": True, "use_spatial": True, "use_dual_pool": True, "use_ema": True},
    "no_eca": {"use_eca": False, "use_spatial": True, "use_dual_pool": True, "use_ema": True},
    "no_spatial": {"use_eca": True, "use_spatial": False, "use_dual_pool": True, "use_ema": True},
    "no_dual_pool": {"use_eca": True, "use_spatial": True, "use_dual_pool": False, "use_ema": True},
    "no_ema": {"use_eca": True, "use_spatial": True, "use_dual_pool": True, "use_ema": False},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Parametre eklemeden eğitim sonundaki salınımları yumuşatan EMA sarmalayıcısı."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.997,
        device: torch.device | None = None,
        warmup_steps: int = 0,
    ):
        self.decay = float(decay)
        self.warmup_steps = max(0, int(warmup_steps))
        self.updates = 0
        self.ema_model = copy.deepcopy(model).eval()
        if device is not None:
            self.ema_model.to(device)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    def _current_decay(self) -> float:
        if self.warmup_steps <= 0:
            return self.decay
        progress = min(1.0, self.updates / float(self.warmup_steps))
        # İlk adımlarda daha hızlı adaptasyon, sonra hedef decay
        return min(self.decay, 0.5 + 0.5 * (1.0 - math.cos(math.pi * progress)) * (self.decay - 0.5))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self._current_decay()
        msd = model.state_dict()
        for k, ema_v in self.ema_model.state_dict().items():
            if k not in msd:
                continue
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(model_v.to(ema_v.device), alpha=1.0 - d)
            else:
                ema_v.copy_(model_v.to(ema_v.device))


def compute_multiclass_ap(
    probs: np.ndarray, targets: np.ndarray, num_classes: int, idx_to_class: dict[int, str]
):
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


def compute_conf_metrics(
    preds: np.ndarray, targets: np.ndarray, num_classes: int, idx_to_class: dict[int, str]
):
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


def compute_class_weights_from_labels(
    labels: list[int], num_classes: int, device: torch.device, power: float = 0.5
):
    counts = np.zeros(num_classes, dtype=np.float32)
    for y_idx in labels:
        if 0 <= y_idx < num_classes:
            counts[y_idx] += 1.0
    weights = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** power, 1.0)
    weights = np.clip(weights, 0.5, 3.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def resolve_label_set_spec(label_set: str) -> tuple[str, tuple[str, ...], dict[int, int], dict[int, str]]:
    key = (label_set or "7cls").lower().strip()
    if key not in LABEL_SETS:
        raise ValueError(f"Unsupported label_set: '{label_set}'. Expected one of {tuple(LABEL_SETS)}.")

    base_map = GlobalValues.emotion_to_idx() if hasattr(GlobalValues, "emotion_to_idx") else {}
    target_names = LABEL_SETS[key]
    old_to_new: dict[int, int] = {}
    new_idx_to_name: dict[int, str] = {}

    for new_idx, name in enumerate(target_names):
        new_idx_to_name[new_idx] = name
        if name in base_map:
            old_to_new[int(base_map[name])] = new_idx

    return key, target_names, old_to_new, new_idx_to_name


class RemappedSubset(Subset):
    """Filtrelenmiş örnekleri 0..C-1 etiket uzayına eşleyen ince sarmalayıcı."""

    def __init__(self, dataset: Dataset, indices: list[int], old_to_new: dict[int, int], raw_labels: list[int]):
        super().__init__(dataset, indices)
        self.old_to_new = old_to_new
        self.remapped_labels = [old_to_new[int(raw_labels[i])] for i in indices]

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        y_int = int(y.item()) if torch.is_tensor(y) else int(y)
        mapped = self.old_to_new[y_int]
        if torch.is_tensor(y):
            return x, torch.tensor(mapped, dtype=y.dtype)
        return x, mapped

    def __getitems__(self, indices: list[int]):
        return [self.__getitem__(int(i)) for i in indices]


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[tuple[torch.Tensor, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def filter_dataset_for_label_set(
    ds: Dataset, label_set: str
) -> tuple[Dataset | RemappedSubset, list[int], dict[int, str], dict[int, int], dict[str, int]]:
    key, target_names, old_to_new, new_idx_to_name = resolve_label_set_spec(label_set)
    raw_labels = [int(v) for v in ds.get_labels()]

    if key == "7cls" and set(target_names) == set(GlobalValues.emotion_classes()):
        dist = {
            new_idx_to_name.get(c, str(c)): int(raw_labels.count(c))
            for c in sorted(set(raw_labels))
        }
        return ds, raw_labels, new_idx_to_name, old_to_new, dist

    kept_indices = [i for i, lbl in enumerate(raw_labels) if lbl in old_to_new]
    if not kept_indices:
        raise RuntimeError(f"No samples matched label_set='{key}' ({target_names}).")

    subset = RemappedSubset(ds, kept_indices, old_to_new, raw_labels)
    mapped_labels = subset.remapped_labels
    dist = {
        new_idx_to_name[c]: int(mapped_labels.count(c))
        for c in range(len(target_names))
    }
    return subset, mapped_labels, new_idx_to_name, old_to_new, dist


def _clamp_weights(weights: np.ndarray, clamp_ratio: float | None) -> np.ndarray:
    if clamp_ratio is not None and clamp_ratio > 0 and len(weights) > 0:
        med = float(np.median(weights))
        if med > 0:
            weights = np.clip(weights, med / clamp_ratio, med * clamp_ratio)
    return weights


def build_sampler_weights_from_labels(
    labels: list[int],
    sampler_mode: str,
    clamp_ratio: float | None = 4.0,
    sources: list[str] | None = None,
) -> torch.Tensor | None:
    mode = (sampler_mode or "none").lower().strip()
    if mode == "none":
        return None

    labels_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_arr)
    w_cls = np.array([1.0 / max(1, counts[y]) for y in labels_arr], dtype=np.float32)
    w_cls = _clamp_weights(w_cls, clamp_ratio)

    if mode == "inverse_class":
        w = torch.tensor(w_cls, dtype=torch.float32)
        return w / w.mean()

    if mode in ("source_balanced", "hybrid_balanced") and sources and len(sources) == len(labels):
        _, inv = np.unique(np.asarray(sources, dtype=str), return_inverse=True)
        src_counts = np.bincount(inv)
        w_src = np.array([1.0 / max(1, src_counts[i]) for i in inv], dtype=np.float32)
        w_src = _clamp_weights(w_src, clamp_ratio)
        combined = w_src if mode == "source_balanced" else np.sqrt(w_cls * w_src)
        w = torch.tensor(combined, dtype=torch.float32)
        return w / w.mean()

    w = torch.tensor(w_cls, dtype=torch.float32)
    return w / w.mean()


def build_sampler_weights(
    dataset: Dataset, sampler_mode: str, clamp_ratio: float | None = 4.0
) -> torch.Tensor | None:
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
        return w / w.mean()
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
        use_eca: bool = True,
        use_spatial: bool = True,
        use_dual_pool: bool = True,
        drop_path: float = 0.0,
        use_ema: bool = True,
        ema_decay: float = 0.997,
        ema_warmup_epochs: int = 2,
        seed: int = 42,
        run_tag: str | None = None,
        label_set: str = "7cls",
        train_override: tuple[object, list[int], dict[int, int], dict[int, str], dict[str, int]] | None = None,
        val_override: tuple[object, list[int], dict[int, int], dict[int, str], dict[str, int]] | None = None,
        save_path_override: str | None = None,
    ):
        self.dataset_name = str(dataset_name).lower().strip()
        self.epochs = int(epochs or GlobalValues.EPOCHS.value)
        self.use_class_weights = use_class_weights
        self.use_tta_val = use_tta_val
        self.channels = channels or [24, 48, 96, 128]
        self.sampler_clamp_ratio = sampler_clamp_ratio
        self.loss_weight_power = loss_weight_power
        self.label_smoothing = label_smoothing
        self.use_eca = use_eca
        self.use_spatial = use_spatial
        self.use_dual_pool = use_dual_pool
        self.drop_path = drop_path
        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.ema_warmup_epochs = max(0, int(ema_warmup_epochs))
        self.seed = int(seed)
        self.run_tag = run_tag
        self.label_set = (label_set or "7cls").lower().strip()
        self.train_override = train_override
        self.val_override = val_override
        self.save_path_override = save_path_override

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
        if self.save_path_override:
            return self.save_path_override
        base = getattr(GlobalValues, "SAVE_PATH", None)
        base_save = base.value if base is not None else "checkpoints/best_model.pth"
        root, ext = os.path.splitext(base_save)
        tag_part = f"_{self.run_tag}" if self.run_tag else ""
        return f"{root}_{self.dataset_name}_{self.label_set}{tag_part}{ext or '.pth'}"

    def _train_model(self):
        set_seed(self.seed)
        device = torch.device(GlobalValues.DEVICE.value)
        use_cuda = device.type == "cuda"
        num_workers = 0

        if self.train_override is not None and self.val_override is not None:
            train_ds, labels_all, idx_to_class, old_to_new, train_dist = self.train_override
            val_ds, _, _, _, val_dist = self.val_override
        else:
            raw_train_ds = Dataset(split=GlobalValues.TRAIN.value, dataset_name=self.dataset_name)
            raw_val_ds = Dataset(split=GlobalValues.VALID.value, dataset_name=self.dataset_name)

            train_ds, labels_all, idx_to_class, old_to_new, train_dist = filter_dataset_for_label_set(
                raw_train_ds, self.label_set
            )
            val_ds, _, _, _, val_dist = filter_dataset_for_label_set(raw_val_ds, self.label_set)

        print(f"[{self.dataset_name} | {self.label_set}] train_dist={train_dist}", flush=True)
        print(f"[{self.dataset_name} | {self.label_set}] val_dist={val_dist}", flush=True)

        num_classes = len(idx_to_class)

        if isinstance(train_ds, RemappedSubset):
            raw_sources = getattr(train_ds.dataset, "sources", None)
            kept_sources = (
                [raw_sources[i] for i in train_ds.indices]
                if isinstance(raw_sources, (list, tuple)) and len(raw_sources) == len(train_ds.dataset)
                else None
            )
            sample_weights = build_sampler_weights_from_labels(
                labels_all,
                self.sampler_mode,
                clamp_ratio=self.sampler_clamp_ratio,
                sources=kept_sources,
            )
        elif isinstance(train_ds, _ListDataset):
            sample_weights = build_sampler_weights_from_labels(
                labels_all,
                self.sampler_mode,
                clamp_ratio=self.sampler_clamp_ratio,
            )
        else:
            sample_weights = build_sampler_weights(
                train_ds, self.sampler_mode, clamp_ratio=self.sampler_clamp_ratio
            )

        if sample_weights is not None and len(sample_weights) > 0:
            sampler = WeightedRandomSampler(
                weights=sample_weights, num_samples=len(train_ds), replacement=True
            )
            print(
                f"[{self.dataset_name} | {self.label_set}] WeightedRandomSampler active (mode={self.sampler_mode}).",
                flush=True,
            )
        else:
            sampler = None

        train_loader = DataLoader(
            train_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=use_cuda,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_cuda,
        )

        model = HybridLiExMiniXceptionNet(
            in_channels=1,
            num_classes=num_classes,
            channels=self.channels,
            dropout=0.4,
            use_eca=self.use_eca,
            use_spatial=self.use_spatial,
            use_dual_pool=self.use_dual_pool,
            drop_path=self.drop_path,
        ).to(device)

        steps_per_epoch = max(1, len(train_loader))
        ema = (
            ModelEMA(
                model,
                decay=self.ema_decay,
                device=device,
                warmup_steps=self.ema_warmup_epochs * steps_per_epoch,
            )
            if self.use_ema
            else None
        )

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
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        save_path = self._save_path()
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        best_score = -1.0
        history = []

        for epoch in range(self.epochs):
            model.train()
            tr_loss = tr_correct = tr_total = 0

            for x, y in train_loader:
                x, y = x.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

                if ema is not None:
                    ema.update(model)

                tr_loss += loss.item() * y.size(0)
                tr_correct += logits.argmax(1).eq(y).sum().item()
                tr_total += y.size(0)

            scheduler.step()

            eval_model = ema.ema_model if ema is not None else model
            eval_model.eval()
            va_loss = va_correct = va_total = 0
            probs_list, targets_list = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        logits = eval_model(x)
                        va_loss += val_ce(logits, y).item() * y.size(0)

                    probs = predict_with_tta(eval_model, x, use_flip_tta=self.use_tta_val).cpu().numpy()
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
                torch.save(eval_model.state_dict(), save_path)
                metrics = {
                    "dataset": self.dataset_name,
                    "label_set": self.label_set,
                    "classes": [idx_to_class[i] for i in range(num_classes)],
                    "excluded_classes": sorted(
                        set(GlobalValues.emotion_classes()) - set(idx_to_class.values())
                    ),
                    "label_remap": {str(k): int(v) for k, v in old_to_new.items()},
                    "run_tag": self.run_tag,
                    "seed": self.seed,
                    "channels": self.channels,
                    "ablation": {
                        "use_eca": self.use_eca,
                        "use_spatial": self.use_spatial,
                        "use_dual_pool": self.use_dual_pool,
                        "drop_path": self.drop_path,
                        "use_ema": self.use_ema,
                        "ema_decay": self.ema_decay,
                    },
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
                f"[{self.dataset_name} | {self.label_set}] Ep {epoch+1}/{self.epochs} | "
                f"TrLoss: {rec['train_loss']:.4f} | TrAcc: {rec['train_acc_pct']:.2f}% | "
                f"VaLoss: {rec['val_loss']:.4f} | VaAcc: {rec['val_acc_pct']:.2f}% | "
                f"BalAcc: {rec['val_balanced_acc_pct']:.2f}% | F1: {rec['val_macro_f1_pct']:.2f}% | "
                f"AP: {rec['val_macro_ap_pct']:.2f}%",
                flush=True,
            )

        with open(os.path.splitext(save_path)[0] + "_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)


def run_ck_cv(
    n_splits: int = 5,
    label_set: str = "4cls",
    channels: list[int] | None = None,
    variants: tuple[str, ...] = ("full", "no_ema"),
    seed: int = 42,
    ckpt_dir: str = "checkpoints/ck_cv",
    out_dir: str = "eval_outputs/ck_cv",
    **kwargs,
) -> dict:
    """CK+ için stratified K-fold çapraz doğrulama (diğer veri setlerine dokunmaz)."""
    raw_train = Dataset(split=GlobalValues.TRAIN.value, dataset_name="ck")
    raw_val = Dataset(split=GlobalValues.VALID.value, dataset_name="ck")

    ds_train, y_train, idx_to_class, old_to_new, _ = filter_dataset_for_label_set(raw_train, label_set)
    ds_val, y_val, _, _, _ = filter_dataset_for_label_set(raw_val, label_set)

    combined_items: list[tuple[torch.Tensor, int]] = []
    combined_labels: list[int] = []

    for ds_part, y_part in ((ds_train, y_train), (ds_val, y_val)):
        for i in range(len(ds_part)):
            x, y = ds_part[i]
            y_int = int(y.item()) if torch.is_tensor(y) else int(y)
            combined_items.append((x, y_int))
            combined_labels.append(int(y_part[i]))

    labels_arr = np.asarray(combined_labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    manifest: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}

    for variant in variants:
        if variant not in MODULE_ABLATIONS:
            raise ValueError(f"Unsupported ablation variant: '{variant}'.")
        cfg = dict(MODULE_ABLATIONS[variant])
        fold_entries = []
        accs, f1s, bals = [], [], []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(labels_arr)), labels_arr)):
            tr_items = [combined_items[i] for i in tr_idx]
            va_items = [combined_items[i] for i in va_idx]
            tr_labels = [combined_labels[i] for i in tr_idx]
            va_labels = [combined_labels[i] for i in va_idx]

            tr_dist = {idx_to_class[c]: tr_labels.count(c) for c in range(len(idx_to_class))}
            va_dist = {idx_to_class[c]: va_labels.count(c) for c in range(len(idx_to_class))}

            ckpt_path = os.path.join(ckpt_dir, f"ck_{label_set}_{variant}_fold{fold}.pth")
            merged = {**kwargs, **cfg}
            Train(
                dataset_name="ck",
                channels=channels,
                label_set=label_set,
                seed=seed + fold,
                run_tag=f"{variant}_fold{fold}",
                train_override=(_ListDataset(tr_items), tr_labels, idx_to_class, old_to_new, tr_dist),
                val_override=(_ListDataset(va_items), va_labels, idx_to_class, old_to_new, va_dist),
                save_path_override=ckpt_path,
                **merged,
            )
            metrics_path = os.path.splitext(ckpt_path)[0] + "_metrics.json"
            m = json.load(open(metrics_path, "r", encoding="utf-8")) if os.path.exists(metrics_path) else {}
            accs.append(float(m.get("best_val_acc_pct", 0.0)))
            f1s.append(float(m.get("best_val_macro_f1_pct", 0.0)))
            bals.append(float(m.get("best_val_balanced_acc_pct", 0.0)))

            fold_entries.append(
                {
                    "fold": fold,
                    "variant": variant,
                    "checkpoint": ckpt_path,
                    "metrics_json": metrics_path,
                }
            )

        manifest[variant] = fold_entries
        summary[variant] = {
            "n_splits": n_splits,
            "val_acc_mean": round(float(np.mean(accs)), 2),
            "val_acc_std": round(float(np.std(accs)), 2),
            "val_macro_f1_mean": round(float(np.mean(f1s)), 2),
            "val_macro_f1_std": round(float(np.std(f1s)), 2),
            "val_balanced_acc_mean": round(float(np.mean(bals)), 2),
            "val_balanced_acc_std": round(float(np.std(bals)), 2),
            "folds": fold_entries,
        }

    manifest_path = os.path.join(out_dir, f"ck_cv_manifest_{label_set}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"label_set": label_set, "n_splits": n_splits, "variants": manifest}, f, ensure_ascii=False, indent=2)

    summary_path = os.path.join(out_dir, f"ck_cv_{label_set}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return {"manifest_path": manifest_path, "summary_path": summary_path, "summary": summary}


def run_class_ablation(dataset_name: str = "fer2013", channels: list[int] | None = None, **kwargs):
    """Aynı protokolde 7-class ve 4-class ablasyonunu sırayla çalıştırır."""
    results = {}
    for label_set in ("7cls", "4cls"):
        trainer = Train(
            dataset_name=dataset_name,
            channels=channels,
            label_set=label_set,
            **kwargs,
        )
        metrics_path = os.path.splitext(trainer._save_path())[0] + "_metrics.json"
        with open(metrics_path, "r", encoding="utf-8") as f:
            results[label_set] = json.load(f)
    return results


def run_module_ablation(
    dataset_name: str = "fer2013",
    label_set: str = "7cls",
    channels: list[int] | None = None,
    variants: tuple[str, ...] = ("full", "no_eca", "no_spatial", "no_dual_pool", "no_ema"),
    out_dir: str = "eval_outputs",
    **kwargs,
) -> dict[str, dict]:
    """ECA, Spatial, DualPool ve EMA modüllerini ayrı ayrı kapatarak ablasyon koşar."""
    results: dict[str, dict] = {}
    rows: list[dict] = []

    for variant in variants:
        if variant not in MODULE_ABLATIONS:
            raise ValueError(f"Unsupported ablation variant: '{variant}'.")
        cfg = dict(MODULE_ABLATIONS[variant])
        merged = {**kwargs, **cfg}
        trainer = Train(
            dataset_name=dataset_name,
            channels=channels,
            label_set=label_set,
            run_tag=variant,
            **merged,
        )
        metrics_path = os.path.splitext(trainer._save_path())[0] + "_metrics.json"
        with open(metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        results[variant] = m
        rows.append(
            {
                "variant": variant,
                "use_eca": cfg["use_eca"],
                "use_spatial": cfg["use_spatial"],
                "use_dual_pool": cfg["use_dual_pool"],
                "use_ema": cfg["use_ema"],
                "best_epoch": m.get("best_epoch"),
                "best_val_acc_pct": m.get("best_val_acc_pct"),
                "best_val_balanced_acc_pct": m.get("best_val_balanced_acc_pct"),
                "best_val_macro_f1_pct": m.get("best_val_macro_f1_pct"),
                "best_val_macro_ap_pct": m.get("best_val_macro_ap_pct"),
                "checkpoint": trainer._save_path(),
            }
        )

    summary_dir = os.path.join(out_dir, dataset_name, label_set, "module_ablation")
    os.makedirs(summary_dir, exist_ok=True)
    json_path = os.path.join(summary_dir, f"module_ablation_{dataset_name}_{label_set}.json")
    csv_path = os.path.join(summary_dir, f"module_ablation_{dataset_name}_{label_set}.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "variant",
        "use_eca",
        "use_spatial",
        "use_dual_pool",
        "use_ema",
        "best_epoch",
        "best_val_acc_pct",
        "best_val_balanced_acc_pct",
        "best_val_macro_f1_pct",
        "best_val_macro_ap_pct",
        "checkpoint",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return results