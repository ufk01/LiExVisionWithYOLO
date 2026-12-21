import os
import torch
import pickle
import shutil
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from enums.config import GlobalValues


class Dataset(TorchDataset):
    SUPPORTED_DATASETS = (GlobalValues.FER_2013.value, GlobalValues.AFFECTNET.value, 
                          GlobalValues.CK.value, GlobalValues.ALL.value)

    def __init__(self, split=GlobalValues.TRAIN.value, dataset_name=GlobalValues.FER_2013.value):
        self.split = split
        self.dataset_name = dataset_name.lower().strip()

        if self.dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Unsupported dataset_name: '{dataset_name}'. "
                f"Choose from {self.SUPPORTED_DATASETS}."
            )

        if self.split == GlobalValues.TRAIN.value:
            self.transform_pipeline = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(GlobalValues.IMAGE_SIZE.value),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=8),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        elif self.split in (GlobalValues.VALID.value, GlobalValues.TEST.value):
            self.transform_pipeline = transforms.Compose([
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize(GlobalValues.IMAGE_SIZE.value),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            raise ValueError(
                f"Invalid Split Value: {self.split}. 'train', 'valid' and 'test' must be used."
            )

        self.fer_root_dir = GlobalValues.FER2013_DIR.value
        self.fer_train_dir = GlobalValues.FER2013_TRAIN_DIR.value
        self.fer_valid_dir = GlobalValues.FER2013_VALID_DIR.value
        self.fer_test_dir = GlobalValues.FER2013_TEST_DIR.value

        self.ck_root_csv = GlobalValues.CK_CSV.value
        self.ck_root_dir = GlobalValues.CK_DIR.value
        self.ck_train_dir = GlobalValues.CK_TRAIN_DIR.value
        self.ck_valid_dir = GlobalValues.CK_VALID_DIR.value
        self.ck_test_dir = GlobalValues.CK_TEST_DIR.value

        self.affect_root_dir = GlobalValues.AFFETCTNET_DIR.value
        self.affect_train_dir = GlobalValues.AFFETCTNET_TRAIN_DIR.value
        self.affect_valid_dir = GlobalValues.AFFETCTNET_VALIDATION_DIR.value
        self.affect_test_dir = GlobalValues.AFFETCTNET_TEST_DIR.value

        self.samples = []
        self.cache_file = self._get_cache_file_path()

        if os.path.exists(self.cache_file):
            print(
                f"Loading [{self.dataset_name}] {self.split} samples from cache ({self.cache_file})...",
                flush=True
            )
            with open(self.cache_file, GlobalValues.RB.value) as f:
                self.samples = pickle.load(f)
            print(
                f"--> Successfully loaded {len(self.samples)} [{self.dataset_name}] {self.split} samples from cache.",
                flush=True
            )
        else:
            print(
                f"Cache file ({self.cache_file}) not found! Starting scan for [{self.dataset_name}] ({self.split})...",
                flush=True
            )
            self._load_selected_dataset()
            self._save_cache()

    def _get_cache_file_path(self):
        """Her veri seti ve split için ayrı cache dosya yolu üretir."""
        if self.split == GlobalValues.TRAIN.value:
            base_cache = GlobalValues.DATASET_TRAIN_CAHCE_FILE.value
        elif self.split == GlobalValues.VALID.value:
            base_cache = GlobalValues.DATASET_VALID_CAHCE_FILE.value
        else:
            base_cache = GlobalValues.DATASET_TEST_CAHCE_FILE.value

        root, ext = os.path.splitext(base_cache)
        ext = ext if ext else ".pkl"
        return f"{root}_{self.dataset_name}{ext}"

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

    def _folder_dataset(self, root_dir):
        """Klasör yapısındaki görselleri self.samples listesine ekler."""
        if not root_dir or not os.path.exists(root_dir) or not os.path.isdir(root_dir):
            return

        emotion_map = GlobalValues.emotion_to_idx()
        for class_name in os.listdir(root_dir):
            clean_name = class_name.lower().strip()
            if clean_name in emotion_map:
                class_idx = emotion_map[clean_name]
                class_path = os.path.join(root_dir, class_name)
                if os.path.isdir(class_path):
                    for img_name in os.listdir(class_path):
                        img_path = os.path.join(class_path, img_name)
                        if img_path.lower().endswith((
                            GlobalValues.PNG.value,
                            GlobalValues.JPG.value,
                            GlobalValues.JPEG.value
                        )):
                            self.samples.append((GlobalValues.PATH.value, img_path, class_idx))

    def _get_split_dir(self, train_dir, valid_dir, test_dir):
        if self.split == GlobalValues.TRAIN.value:
            return train_dir
        elif self.split == GlobalValues.VALID.value:
            return valid_dir
        elif self.split == GlobalValues.TEST.value:
            return test_dir
        return None

    def _load_fer2013(self):
        target_dir = self._get_split_dir(
            self.fer_train_dir, self.fer_valid_dir, self.fer_test_dir
        )
        if self.fer_root_dir and target_dir:
            self._folder_dataset(target_dir)
            print(f"-> FER2013 ({self.split}) loaded.")
        else:
            print(f"-> FER2013 ({self.split}) path is missing or not configured.")

    def _load_affectnet(self):
        target_dir = self._get_split_dir(
            self.affect_train_dir, self.affect_valid_dir, self.affect_test_dir
        )
        if self.affect_root_dir and target_dir:
            self._folder_dataset(target_dir)
            print(f"-> AffectNet ({self.split}) loaded.")
        else:
            print(f"-> AffectNet ({self.split}) path is missing or not configured.")

    def _load_ck(self):
        target_dir = self._get_split_dir(
            self.ck_train_dir, self.ck_valid_dir, self.ck_test_dir
        )
        if self.ck_root_dir and target_dir:
            self._folder_dataset(target_dir)
            print(f"-> CK+ ({self.split}) loaded.")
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
                flush=True
            )
        except Exception as e:
            print(f"Load Dataset Critical Error: {e}", flush=True)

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
                GlobalValues.JPEG.value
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
            flush=True
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data_type, content, label = self.samples[idx]

        if data_type == GlobalValues.PATH.value:
            image = Image.open(content).convert(GlobalValues.RGB.value)
        else:
            image = content

        if self.transform_pipeline:
            image = self.transform_pipeline(image)

        return image, torch.tensor(label, dtype=torch.long)