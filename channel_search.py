import csv
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import Dataset
from enums.config import GlobalValues
from model import HybridLiExMiniXceptionNet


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
        epochs: int | None = None,
        out_csv: str = "channel_experiments.csv",
        save_best_overall: bool = False,
    ):
        self.candidates = candidates or [
            [16, 32, 64, 128],
            [24, 48, 72, 96],
            [24, 48, 96, 128],
            [32, 64, 128, 256],
        ]
        self.epochs = epochs if epochs is not None else GlobalValues.EPOCHS.value
        self.out_csv = Path(out_csv)
        self.save_best_overall = save_best_overall

    def run(self) -> None:
        device = torch.device(GlobalValues.DEVICE.value)
        num_classes = len(GlobalValues.emotion_to_idx())
        img_size = GlobalValues.IMAGE_SIZE.value
        in_channels = 1  # detector.py ve model.py ile tutarlı tek kanal giriş

        train_dataset = Dataset(split=GlobalValues.TRAIN.value)
        val_dataset = Dataset(split=GlobalValues.VALID.value)

        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise ValueError(
                f"Veri kümesi boş -> train: {len(train_dataset)}, val: {len(val_dataset)}"
            )

        # Windows'ta num_workers=0 tarama sırasında çok daha kararlı çalışır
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
            "channels",
            "num_stages",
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
        overall_best_acc = 0.0

        with self.out_csv.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            for ch in self.candidates:
                print(f"\n--- Denenen Kanal Yapısı: {ch} ---", flush=True)
                model = HybridLiExMiniXceptionNet(
                    in_channels=in_channels,
                    num_classes=num_classes,
                    channels=ch,
                ).to(device)

                total_p, trainable_p = count_params(model)
                size_mb = model_size_mb(model)
                latency_ms, fps = measure_inference(
                    model, in_channels=in_channels, img_size=img_size, device=device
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

                for epoch in range(self.epochs):
                    model.train()
                    running_loss = 0.0
                    correct_train = 0
                    total_train = 0

                    for images, labels in train_loader:
                        images, labels = images.to(device), labels.to(device)
                        optimizer.zero_grad()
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

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_weights = {
                            k: v.cpu().clone() for k, v in model.state_dict().items()
                        }

                    print(
                        f"[{ch}] Epoch [{epoch+1}/{self.epochs}] "
                        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%",
                        flush=True,
                    )

                row = {
                    "channels": str(ch),
                    "num_stages": len(ch) - 1,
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
                print(f"Kaydedildi -> {row}", flush=True)

                if (
                    self.save_best_overall
                    and best_weights is not None
                    and best_val_acc > overall_best_acc
                ):
                    overall_best_acc = best_val_acc
                    torch.save(best_weights, GlobalValues.SAVE_PATH.value)
                    print(
                        f"--> Yeni genel en iyi model kaydedildi ({ch}, Val Acc: {overall_best_acc*100:.2f}%)",
                        flush=True,
                    )