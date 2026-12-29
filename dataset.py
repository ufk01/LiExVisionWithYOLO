from collections import Counter
import os
import pickle
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms

from enums.config import GlobalValues


def _get_enum_value(name: str, fallback: str | None = None) -> str | None:
    member = getattr(GlobalValues, name, None)
    if member is not None:
        return member.value
    return fallback


class Dataset(TorchDataset):
    SUPPORTED_DATASETS = (
        GlobalValues.FER_2013.value,
        GlobalValues.AFFECTNET.value,
        GlobalValues.CK.value,
        GlobalValues.ALL.value,
    )

    FINAL_SOURCE_MAP = {
        "fer2013": "fer",
        "affectnet": "affectnet",
        "ck": "ck",
    }

    def __init__(
        self,
        split=GlobalValues.TRAIN.value,
        dataset_name=GlobalValues.FER_2013.value,
        use_random_erasing: bool = True,
    ):
        self.split = split
        self.dataset_name = str(dataset_name).lower().strip()
        self.use_random_erasing = bool(use_random_erasing)

        if self.dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset_name: '{dataset_name}'. "
                f"Choose from {self.SUPPORTED_DATASETS}."
            )

        if self.split == GlobalValues.TRAIN.value:
            train_transforms = [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(GlobalValues.IMAGE_SIZE.value),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ColorJitter(brightness=0.12, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ]
            if self.use_random_erasing:
                train_transforms.append(
                    transforms.RandomErasing(
                        p=0.15,
                        scale=(0.02, 0.08),
                        ratio=(0.5, 2.0),
                        value=0.0,
                    )
                )
            self.transform_pipeline = transforms.Compose(train_transforms)
        elif self.split in (GlobalValues.VALID.value, GlobalValues.TEST.value):
            self.transform_pipeline = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(GlobalValues.IMAGE_SIZE.value),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5]),
            ])
        else:
            raise ValueError(
                f"Invalid Split Value: {self.split}. 'train', 'valid' and 'test' must be used."
            )

        self.final_root_dir = _get_enum_value("FINAL_DATASET_DIR", "dataset/final_dataset")

        self.fer_root_dir = GlobalValues.FER2013_DIR.value
        self.fer_train_dir = GlobalValues.FER2013_TRAIN_DIR.value
        self.fer_valid_dir = GlobalValues.FER2013_VALID_DIR.value
        self.fer_test_dir = GlobalValues.FER2013_TEST_DIR.value

        self.ck_root_csv = GlobalValues.CK_CSV.value
        self.ck_root_dir = GlobalValues.CK_DIR.value
        self.ck_train_dir = GlobalValues.CK_TRAIN_DIR.value
        self.ck_valid_dir = GlobalValues.CK_VALID_DIR.value
        self.ck_test_dir = GlobalValues.CK_TEST_DIR.value

        self.affect_root_dir = _get_enum_value("AFFECTNET_DIR")
        self.affect_train_dir = _get_enum_value("AFFECTNET_TRAIN_DIR")
        self.affect_valid_dir = _get_enum_value("AFFECTNET_VALIDATION_DIR")
        self.affect_test_dir = _get_enum_value("AFFECTNET_TEST_DIR")

        self.samples = []
        self.cache_file = self._get_cache_file_path()

        if self.cache_file and os.path.exists(self.cache_file):
            print(
                f"Loading [{self.dataset_name}] {self.split} samples from cache ({self.cache_file})...",
                flush=True,
            )
            with open(self.cache_file, GlobalValues.RB.value) as f:
                self.samples = pickle.load(f)
            print(
                f"--> Successfully loaded {len(self.samples)} [{self.dataset_name}] {self.split} samples from cache.",
                flush=True,
            )
        else:
            print(
                f"Cache file ({self.cache_file}) not found! Starting scan for [{self.dataset_name}] ({self.split})...",
                flush=True,
            )
            self._load_selected_dataset()
            if self.samples:
                self._save_cache()
            else:
                print(
                    f"Warning: [{self.dataset_name}] {self.split} has 0 samples; skipping cache save.",
                    flush=True,
                )

    def _get_cache_file_path(self):
        """Her veri seti ve split için ayrı cache dosya yolu üretir."""
        if self.split == GlobalValues.TRAIN.value:
            base_cache = _get_enum_value("DATASET_TRAIN_CACHE_FILE", "cache/train.pkl")
        elif self.split == GlobalValues.VALID.value:
            base_cache = _get_enum_value("DATASET_VALID_CACHE_FILE", "cache/valid.pkl")
        else:
            base_cache = _get_enum_value("DATASET_TEST_CACHE_FILE", "cache/test.pkl")

        root, ext = os.path.splitext(base_cache)
        ext = ext if ext else ".pkl"
        return f"{root}_{self.dataset_name}_final{ext}"

    def _save_cache(self):
        """Seçili veri setinin samples listesini diske kaydeder."""
        try:
            cache_dir = os.path.dirname(self.cache_file)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            print(f"Saving [{self.dataset_name}] {self.split} cache to {self.cache_file}...", flush=True)
            with open(self.cache_file, GlobalValues.WB.value) as f:
                pickle.dump(self.samples, f)
            print("-> Cache saved successfully.", flush=True)
        except Exception as e:
            print(f"Could not save cache samples. Error: {e}", flush=True)

    @staticmethod
    def _normalize_emotion_name(class_name: str) -> str:
        cleaned = class_name.lower().strip()
        if cleaned == "suprise":
            return "surprise"
        return cleaned

    def _folder_dataset(self, root_dir):
        """Klasör yapısındaki görselleri self.samples listesine ekler."""
        if not root_dir or not os.path.exists(root_dir) or not os.path.isdir(root_dir):
            return

        emotion_map = GlobalValues.emotion_to_idx()
        exts = (
            GlobalValues.PNG.value,
            GlobalValues.JPG.value,
            GlobalValues.JPEG.value,
        )
        for class_name in os.listdir(root_dir):
            clean_name = self._normalize_emotion_name(class_name)
            if clean_name == "contempt":
                continue
            if clean_name in emotion_map:
                class_idx = emotion_map[clean_name]
                class_path = os.path.join(root_dir, class_name)
                if os.path.isdir(class_path):
                    for img_name in os.listdir(class_path):
                        img_path = os.path.join(class_path, img_name)
                        if img_path.lower().endswith(exts):
                            self.samples.append((GlobalValues.PATH.value, img_path, class_idx))

    def _resolve_final_split_dir(self, source_key: str) -> str | None:
        final_sub = self.FINAL_SOURCE_MAP.get(source_key)
        if not final_sub or not self.final_root_dir:
            return None

        split_candidates = (
            ("valid", "validation") if self.split == GlobalValues.VALID.value else (self.split,)
        )
        for split_name in split_candidates:
            candidate = os.path.join(self.final_root_dir, final_sub, split_name)
            if os.path.isdir(candidate):
                return candidate
        return None

    def _get_split_dir(self, train_dir, valid_dir, test_dir):
        if self.split == GlobalValues.TRAIN.value:
            return train_dir
        if self.split == GlobalValues.VALID.value:
            return valid_dir
        if self.split == GlobalValues.TEST.value:
            return test_dir
        return None

    def _load_fer2013(self):
        target_dir = self._resolve_final_split_dir("fer2013") or self._get_split_dir(
            self.fer_train_dir, self.fer_valid_dir, self.fer_test_dir
        )
        if target_dir and os.path.isdir(target_dir):
            self._folder_dataset(target_dir)
            print(f"-> FER2013 ({self.split}) loaded from {target_dir}.")
        else:
            print(f"-> FER2013 ({self.split}) path is missing or not configured.")

    def _load_affectnet(self):
        target_dir = self._resolve_final_split_dir("affectnet") or self._get_split_dir(
            self.affect_train_dir, self.affect_valid_dir, self.affect_test_dir
        )
        if target_dir and os.path.isdir(target_dir):
            self._folder_dataset(target_dir)
            print(f"-> AffectNet ({self.split}) loaded from {target_dir}.")
        else:
            print(f"-> AffectNet ({self.split}) path is missing or not configured.")

    def _load_ck(self):
        target_dir = self._resolve_final_split_dir("ck") or self._get_split_dir(
            self.ck_train_dir, self.ck_valid_dir, self.ck_test_dir
        )
        if target_dir and os.path.isdir(target_dir):
            self._folder_dataset(target_dir)
            print(f"-> CK+ ({self.split}) loaded from {target_dir}.")
        else:
            print(f"-> CK+ ({self.split}) path is missing or not configured.")

    def _load_selected_dataset(self):
        """Seçilen veri setini (veya 'all' ise hepsini) yükler."""
        try:
            print(f"Loading dataset='{self.dataset_name}' for split='{self.split}'...", flush=True)

            if self.dataset_name == GlobalValues.FER_2013.value:
                self._load_fer2013()
            elif self.dataset_name == GlobalValues.AFFECTNET.value:
                self._load_affectnet()
            elif self.dataset_name == GlobalValues.CK.value:
                self._load_ck()
            elif self.dataset_name == GlobalValues.ALL.value:
                self._load_fer2013()
                self._load_affectnet()
                self._load_ck()

            print(
                f"-> Total Loaded [{self.dataset_name}] {self.split} Samples: {len(self.samples)}",
                flush=True,
            )
        except Exception as e:
            print(f"Load Dataset Critical Error: {e}", flush=True)

    def _infer_sample_source(self, data_type, content):
        """Cache şemasını değiştirmeden örnek kaynağını (fer2013/affectnet/ck) çıkarır."""
        if data_type != GlobalValues.PATH.value or not isinstance(content, str):
            return self.dataset_name if self.dataset_name != GlobalValues.ALL.value else "tensor"

        norm_path = os.path.normpath(content).lower()
        final_prefix = os.path.normpath(self.final_root_dir).lower() if self.final_root_dir else ""
        if final_prefix and norm_path.startswith(final_prefix + os.sep):
            rel = norm_path[len(final_prefix) + 1 :].split(os.sep, 1)[0]
            if rel == "fer":
                return "fer2013"
            if rel in ("affectnet", "ck"):
                return rel

        candidates = {
            "fer2013": [self.fer_root_dir, self.fer_train_dir, self.fer_valid_dir, self.fer_test_dir],
            "affectnet": [self.affect_root_dir, self.affect_train_dir, self.affect_valid_dir, self.affect_test_dir],
            "ck": [self.ck_root_dir, self.ck_train_dir, self.ck_valid_dir, self.ck_test_dir],
        }
        for source, dirs in candidates.items():
            for d in dirs:
                if d:
                    norm_d = os.path.normpath(d).lower()
                    if norm_path.startswith(norm_d + os.sep) or source in norm_path:
                        return source
        return "unknown"

    def get_labels(self):
        return [int(label) for _, _, label in self.samples]

    def get_class_counts(self, include_names=True):
        counts = Counter(self.get_labels())
        idx_to_emotion = GlobalValues.idx_to_emotion()
        ordered_indices = sorted(set(idx_to_emotion.keys()) | set(counts.keys()))

        result = {}
        for idx in ordered_indices:
            key = idx_to_emotion.get(idx, str(idx)) if include_names else idx
            result[key] = int(counts.get(idx, 0))
        return result

    def get_source_counts(self):
        source_counts = Counter(
            self._infer_sample_source(data_type, content)
            for data_type, content, _ in self.samples
        )
        return dict(source_counts)

    def get_distribution_summary(self, print_report=True):
        total = len(self.samples)
        class_counts = self.get_class_counts(include_names=True)
        source_counts = self.get_source_counts()

        class_ratios = {
            name: round((cnt / total) * 100.0, 2) if total > 0 else 0.0
            for name, cnt in class_counts.items()
        }
        source_ratios = {
            src: round((cnt / total) * 100.0, 2) if total > 0 else 0.0
            for src, cnt in source_counts.items()
        }

        summary = {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "total": total,
            "source_counts": source_counts,
            "source_ratios_pct": source_ratios,
            "class_counts": class_counts,
            "class_ratios_pct": class_ratios,
        }

        if print_report:
            print(
                f"[{self.dataset_name} | {self.split}] total={total} | "
                f"sources={source_counts} | classes={class_counts}",
                flush=True,
            )
        return summary

    def _weights_from_counter(self, keys, counter):
        weight_map = {k: 1.0 / cnt for k, cnt in counter.items() if cnt > 0}
        return np.array([weight_map[k] for k in keys], dtype=np.float64)

    def get_sample_weights(self, mode="inverse_class", clamp_ratio=None):
        """WeightedRandomSampler için örnek ağırlık tensörü üretir."""
        if not self.samples:
            return torch.empty(0, dtype=torch.double)

        labels = self.get_labels()
        class_counts = Counter(labels)

        if mode == "inverse_class":
            weights = self._weights_from_counter(labels, class_counts)
        elif mode == "source_balanced":
            sources = [self._infer_sample_source(dt, cnt) for dt, cnt, _ in self.samples]
            source_counts = Counter(sources)
            weights = self._weights_from_counter(sources, source_counts)
        elif mode == "hybrid_balanced":
            sources = [self._infer_sample_source(dt, cnt) for dt, cnt, _ in self.samples]
            source_counts = Counter(sources)
            w_cls = self._weights_from_counter(labels, class_counts)
            w_src = self._weights_from_counter(sources, source_counts)
            weights = np.sqrt(w_cls * w_src)
        else:
            raise ValueError(
                f"Unsupported weight mode: '{mode}'. "
                "Use 'inverse_class', 'source_balanced', or 'hybrid_balanced'."
            )

        if clamp_ratio is not None and clamp_ratio > 0:
            median_w = np.median(weights)
            if median_w > 0:
                weights = np.clip(weights, median_w / clamp_ratio, median_w * clamp_ratio)

        weights = weights / weights.mean()
        return torch.as_tensor(weights, dtype=torch.double)

    def _csv_ck_dataset(self, csv_path):
        if csv_path and os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                try:
                    pixels = np.fromstring(row[GlobalValues.PIXELS.value], sep=" ")
                    image_array = pixels.reshape(48, 48).astype(np.uint8)
                    label = int(row[GlobalValues.EMOTION.value])
                    pil_img = Image.fromarray(image_array).convert(GlobalValues.L.value)
                    self.samples.append((GlobalValues.TENSOR.value, pil_img, label))
                except Exception:
                    continue

    def _convert_ck_csv_to_images(self):
        idx_to_emotion_map = GlobalValues.idx_to_emotion()
        base_dir = os.path.dirname(GlobalValues.CK_CSV.value)
        if not os.path.exists(GlobalValues.CK_CSV.value):
            print(f"CSV file cannot found: {GlobalValues.CK_CSV.value}")
            return

        df = pd.read_csv(GlobalValues.CK_CSV.value)
        print("CK+ pixel data converting to the image...", flush=True)
        for idx, row in df.iterrows():
            try:
                pixels = np.fromstring(row[GlobalValues.PIXELS.value], sep=" ")
                image_array = pixels.reshape(48, 48).astype(np.uint8)
                label_idx = int(row[GlobalValues.EMOTION.value])
                if label_idx not in idx_to_emotion_map:
                    continue
                emotion_label = idx_to_emotion_map[label_idx]

                class_dir = os.path.join(base_dir, emotion_label)
                os.makedirs(class_dir, exist_ok=True)

                img = Image.fromarray(image_array)
                img.save(os.path.join(class_dir, f"ck_{idx}.png"))
            except Exception:
                continue
        print("-> CK+ convert process is done.", flush=True)

    def _convert_affectnet_categorize_images(self, root_dir):
        emotion_to_idx = GlobalValues.affectnet_emotion_to_idx()
        clean_root = root_dir.strip().rstrip("/\\")
        images_dir = f"{clean_root}/images"
        labels_dir = f"{clean_root}/labels"
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"AffectNet directory cannot be found: {root_dir}", flush=True)
            return

        print(f"AffectNet ({os.path.basename(root_dir)}) data are categorizing...", flush=True)

        success_count = 0
        skipped_count = 0

        for img_name in os.listdir(images_dir):
            if not img_name.lower().endswith((
                GlobalValues.PNG.value,
                GlobalValues.JPG.value,
                GlobalValues.JPEG.value,
            )):
                continue
            base_name, _ = os.path.splitext(img_name)
            txt_name = base_name + ".txt"

            txt_path = f"{labels_dir}/{txt_name}"
            img_path = f"{images_dir}/{img_name}"

            if os.path.exists(txt_path):
                try:
                    with open(txt_path, GlobalValues.R.value) as f:
                        line = f.readline().strip()
                        if not line:
                            continue
                        parts = line.split()
                        kaggle_label_idx = int(parts[0])
                        emotion_name = emotion_to_idx.get(kaggle_label_idx, None)
                        if emotion_name:
                            target_class_dir = f"{clean_root}/{emotion_name}"
                            os.makedirs(target_class_dir, exist_ok=True)
                            target_img_path = f"{target_class_dir}/{img_name}"
                            if not os.path.exists(target_img_path):
                                shutil.copy(img_path, target_img_path)
                            success_count += 1
                        else:
                            skipped_count += 1
                except Exception:
                    continue

        print(
            f"-> AffectNet classification is successful: {success_count}, Skipped: {skipped_count}",
            flush=True,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data_type, content, label = self.samples[idx]

        if data_type == GlobalValues.PATH.value:
            with Image.open(content) as img:
                image = img.convert(GlobalValues.L.value)
        else:
            image = content

        if self.transform_pipeline:
            image = self.transform_pipeline(image)

        return image, torch.tensor(label, dtype=torch.long)