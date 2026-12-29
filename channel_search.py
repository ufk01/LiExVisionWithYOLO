import csv
import logging
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import Dataset
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet


def _build_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("channel_search")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)

        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)

        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)

    return logger


def _format_device_info(device: torch.device) -> str:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        return f"CUDA:{idx} ({props.name}, {vram_gb:.2f} GB VRAM)"
    return f"CPU (torch_threads={torch.get_num_threads()})"


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_size_mb(model: nn.Module) -> float:
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024 ** 2)


def measure_inference(
    model: nn.Module,
    in_channels: int,
    img_size: tuple[int, int],
    device: torch.device,
    warmup: int = 15,
    runs: int = 100,
) -> tuple[float, float]:
    model.eval()
    h, w = img_size
    dummy = torch.randn(1, in_channels, h, w, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    avg_ms = (elapsed / runs) * 1000.0
    fps = runs / elapsed if elapsed > 0 else 0.0
    return avg_ms, fps


class ChannelSearcher:
    def __init__(
        self,
        candidates: list[list[int]] | None = None,
        dataset_name: str = GlobalValues.FER_2013.value,
        epochs: int | None = None,
        out_csv: str = "channel_experiments.csv",
        log_file: str | None = "channel_search.log",
        save_best_overall: bool = False,
        use_eca: bool = True,
        use_spatial: bool = True,
        use_dual_pool: bool = True,
        drop_path: float = 0.0,
    ):
        self.candidates = candidates or [
            [16, 32, 64, 128],
            [24, 48, 72, 96],
            [24, 48, 96, 128],
            [32, 64, 128, 256],
        ]
        self.dataset_name = dataset_name
        self.epochs = epochs if epochs is not None else GlobalValues.EPOCHS.value
        self.out_csv = Path(out_csv)
        self.log_path = Path(log_file) if log_file else self.out_csv.with_suffix(".log")
        self.save_best_overall = save_best_overall
        self.use_eca = use_eca
        self.use_spatial = use_spatial
        self.use_dual_pool = use_dual_pool
        self.drop_path = drop_path

    def run(self) -> None:
        logger = _build_logger(self.log_path)
        device = torch.device(GlobalValues.DEVICE.value)
        num_classes = len(GlobalValues.emotion_to_idx())
        img_size = GlobalValues.IMAGE_SIZE.value
        in_channels = 1

        logger.info(
            "ChannelSearch basladi | dataset=%s | device=%s | candidates=%d | epochs=%d | classes=%d | batch_size=%d",
            self.dataset_name,
            _format_device_info(device),
            len(self.candidates),
            self.epochs,
            num_classes,
            GlobalValues.BATCH_SIZE.value,
        )

        train_dataset = Dataset(split=GlobalValues.TRAIN.value, dataset_name=self.dataset_name)
        val_dataset = Dataset(split=GlobalValues.VALID.value, dataset_name=self.dataset_name)

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise ValueError(
                f"Veri kümesi boş -> train: {len(train_dataset)}, val: {len(val_dataset)}"
            )

        logger.info("Veri setleri hazir | train=%d | val=%d", len(train_dataset), len(val_dataset))

        train_loader = DataLoader(
            train_dataset,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=GlobalValues.BATCH_SIZE.value,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        fieldnames = [
            "dataset_name",
            "channels",
            "num_stages",
            "use_eca",
            "use_spatial",
            "use_dual_pool",
            "drop_path",
            "total_params",
            "trainable_params",
            "size_mb",
            "latency_ms",
            "fps",
            "best_val_acc",
            "best_val_loss",
            "epochs_run",
        ]

        write_header = not self.out_csv.exists()
        overall_best_acc = -1.0
        search_start = time.perf_counter()

        with self.out_csv.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            total_candidates = len(self.candidates)
            for cand_idx, ch in enumerate(self.candidates, start=1):
                cand_start = time.perf_counter()
                logger.info(
                    "Aday [%d/%d] basliyor | channels=%s | dataset=%s | device=%s",
                    cand_idx,
                    total_candidates,
                    ch,
                    self.dataset_name,
                    device.type.upper(),
                )

                model = HybridLiExMiniXceptionNet(
                    in_channels=in_channels,
                    num_classes=num_classes,
                    channels=ch,
                    use_eca=self.use_eca,
                    use_spatial=self.use_spatial,
                    use_dual_pool=self.use_dual_pool,
                    drop_path=self.drop_path,
                ).to(device)

                total_p, trainable_p = count_params(model)
                size_mb = model_size_mb(model)
                latency_ms, fps = measure_inference(
                    model, in_channels=in_channels, img_size=img_size, device=device
                )
                logger.info(
                    "Aday [%d/%d] ozet | params=%d (trainable=%d) | size=%.2f MB | latency=%.2f ms (%.1f FPS)",
                    cand_idx,
                    total_candidates,
                    total_p,
                    trainable_p,
                    size_mb,
                    latency_ms,
                    fps,
                )

                optimizer = optim.AdamW(
                    model.parameters(),
                    lr=GlobalValues.LEARNING_RATE.value,
                    weight_decay=1e-4,
                )
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode=GlobalValues.MIN.value,
                    patience=3,
                    factor=0.5,
                )

                best_val_acc = 0.0
                best_val_loss = float("inf")
                best_weights = None
                epoch_durations: list[float] = []

                for epoch in range(self.epochs):
                    epoch_start = time.perf_counter()
                    current_lr = optimizer.param_groups[0]["lr"]

                    model.train()
                    running_loss = 0.0
                    correct_train = 0
                    total_train = 0

                    for images, labels in train_loader:
                        images, labels = images.to(device), labels.to(device)
                        optimizer.zero_grad(set_to_none=True)
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        optimizer.step()

                        running_loss += loss.item() * images.size(0)
                        _, predicted = outputs.max(1)
                        total_train += labels.size(0)
                        correct_train += predicted.eq(labels).sum().item()

                    train_loss = running_loss / len(train_loader.dataset)
                    train_acc = correct_train / total_train

                    model.eval()
                    val_loss_sum = 0.0
                    correct_val = 0
                    total_val = 0

                    with torch.inference_mode():
                        for images, labels in val_loader:
                            images, labels = images.to(device), labels.to(device)
                            outputs = model(images)
                            loss = criterion(outputs, labels)

                            val_loss_sum += loss.item() * images.size(0)
                            _, predicted = outputs.max(1)
                            total_val += labels.size(0)
                            correct_val += predicted.eq(labels).sum().item()

                    val_loss = val_loss_sum / len(val_loader.dataset)
                    val_acc = correct_val / total_val
                    scheduler.step(val_loss)

                    epoch_sec = time.perf_counter() - epoch_start
                    epoch_durations.append(epoch_sec)
                    avg_epoch_sec = sum(epoch_durations) / len(epoch_durations)
                    remaining_epochs_in_cand = self.epochs - (epoch + 1)
                    eta_cand_sec = remaining_epochs_in_cand * avg_epoch_sec

                    improved = ""
                    best_val_loss = min(best_val_loss, val_loss)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        improved = " [BEST]"

                    logger.info(
                        "[%s | %s] Aday [%d/%d] Epoch [%d/%d] lr=%.2e | "
                        "Train Loss: %.4f Acc: %.2f%% | Val Loss: %.4f Acc: %.2f%%%s | "
                        "%.1fs (ETA aday: %.0fs)",
                        device.type.upper(),
                        ch,
                        cand_idx,
                        total_candidates,
                        epoch + 1,
                        self.epochs,
                        current_lr,
                        train_loss,
                        train_acc * 100,
                        val_loss,
                        val_acc * 100,
                        improved,
                        epoch_sec,
                        eta_cand_sec,
                    )

                row = {
                    "dataset_name": self.dataset_name,
                    "channels": str(ch),
                    "num_stages": len(ch) - 1,
                    "use_eca": self.use_eca,
                    "use_spatial": self.use_spatial,
                    "use_dual_pool": self.use_dual_pool,
                    "drop_path": self.drop_path,
                    "total_params": total_p,
                    "trainable_params": trainable_p,
                    "size_mb": round(size_mb, 4),
                    "latency_ms": round(latency_ms, 3),
                    "fps": round(fps, 2),
                    "best_val_acc": round(best_val_acc * 100, 2),
                    "best_val_loss": round(best_val_loss, 6),
                    "epochs_run": self.epochs,
                }
                writer.writerow(row)
                csv_file.flush()
                cand_elapsed = time.perf_counter() - cand_start
                logger.info(
                    "Aday [%d/%d] tamamlandi (%.1fs) -> CSV kaydedildi: best_val_acc=%.2f%% best_val_loss=%.6f",
                    cand_idx,
                    total_candidates,
                    cand_elapsed,
                    row["best_val_acc"],
                    row["best_val_loss"],
                )

                if self.save_best_overall and best_weights is not None and best_val_acc > overall_best_acc:
                    overall_best_acc = best_val_acc
                    save_path = Path(GlobalValues.SAVE_PATH.value)
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(best_weights, save_path)
                    logger.info(
                        "Yeni genel en iyi model kaydedildi -> %s (ch=%s, Val Acc: %.2f%%)",
                        save_path,
                        ch,
                        overall_best_acc * 100,
                    )

        total_elapsed = time.perf_counter() - search_start
        logger.info("ChannelSearch bitti | toplam sure=%.1fs | csv=%s | log=%s", total_elapsed, self.out_csv, self.log_path)