from pathlib import Path
import random
import shutil

EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
EXTS = {".png", ".jpg", ".jpeg"}
SEED = 42


def _normalize_emotion_name(name: str) -> str | None:
    cleaned = name.lower().strip()
    if cleaned == "suprise":
        return "surprise"
    if cleaned == "contempt":
        return None
    return cleaned if cleaned in EMOTIONS else None


def _list_images(class_dir: Path) -> list[Path]:
    if not class_dir.exists() or not class_dir.is_dir():
        return []
    return sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in EXTS
    )


def _copy_files(files: list[Path], dst_dir: Path, prefix: str) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for idx, src in enumerate(files):
        dst = dst_dir / f"{prefix}_{idx:06d}_{src.name}"
        if not dst.exists():
            shutil.copy2(src, dst)
        copied += 1
    return copied


def _find_class_dir(split_dir: Path, emotion: str) -> Path | None:
    if not split_dir.exists():
        return None
    for child in split_dir.iterdir():
        if child.is_dir() and _normalize_emotion_name(child.name) == emotion:
            return child
    return None


def build_final_dataset(base_dir: Path = Path("dataset")) -> None:
    final_root = base_dir / "final_dataset"
    rng = random.Random(SEED)

    fer_root = base_dir / "Fer2013_Dataset"
    affect_root = base_dir / "AffectNet_Dataset"
    ck_root = base_dir / "CK+_Dataset"

    # 1. FER2013: train -> train (%85) + valid (%15), test -> test
    for emotion in EMOTIONS:
        src_train = _find_class_dir(fer_root / "train", emotion)
        if src_train:
            imgs = _list_images(src_train)
            rng.shuffle(imgs)
            val_cut = max(1, int(len(imgs) * 0.15)) if len(imgs) > 1 else 0
            valid_imgs = imgs[:val_cut]
            train_imgs = imgs[val_cut:]
            _copy_files(train_imgs, final_root / "fer" / "train" / emotion, "fer_tr")
            _copy_files(valid_imgs, final_root / "fer" / "valid" / emotion, "fer_va")

        src_test = _find_class_dir(fer_root / "test", emotion)
        if src_test:
            _copy_files(_list_images(src_test), final_root / "fer" / "test" / emotion, "fer_te")

    # 2. AffectNet: train / valid / test (contempt dışlanır)
    split_aliases = {
        "train": ("train",),
        "valid": ("valid", "validation"),
        "test": ("test",),
    }
    for dst_split, candidates in split_aliases.items():
        src_split = next((affect_root / s for s in candidates if (affect_root / s).exists()), None)
        if not src_split:
            continue
        for emotion in EMOTIONS:
            src_cls = _find_class_dir(src_split, emotion)
            if src_cls:
                _copy_files(
                    _list_images(src_cls),
                    final_root / "affectnet" / dst_split / emotion,
                    f"aff_{dst_split[:2]}",
                )

    # 3. CK+: kök altındaki 7 sınıf -> train (%70) / valid (%15) / test (%15)
    for emotion in EMOTIONS:
        src_cls = _find_class_dir(ck_root, emotion)
        if not src_cls:
            continue
        imgs = _list_images(src_cls)
        rng.shuffle(imgs)
        n = len(imgs)
        tr_cut = int(n * 0.70)
        va_cut = tr_cut + int(n * 0.15)
        _copy_files(imgs[:tr_cut], final_root / "ck" / "train" / emotion, "ck_tr")
        _copy_files(imgs[tr_cut:va_cut], final_root / "ck" / "valid" / emotion, "ck_va")
        _copy_files(imgs[va_cut:], final_root / "ck" / "test" / emotion, "ck_te")

    print(f"Done. Final dataset ready at: {final_root}", flush=True)


if __name__ == "__main__":
    build_final_dataset()