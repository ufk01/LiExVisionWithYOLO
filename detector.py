from collections import Counter, deque
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from enums.config import GlobalValues


class FaceDetector:
    def __init__(
        self,
        model_path=GlobalValues.YOLO_MODEL_PATH.value,
        target_class_id=0,
        conf_threshold=0.7,
        use_flip_tta: bool = True,
        history_len: int = 5,
    ):
        self.device = torch.device(GlobalValues.DEVICE.value)
        self.model = YOLO(model_path)
        self.target_class_id = target_class_id
        self.conf_threshold = conf_threshold
        self.use_flip_tta = bool(use_flip_tta)

        self.last_update_time = 0.0
        self.cached_emotion_text = GlobalValues.ANALYZING.value
        self.update_interval = 0.1
        self.prediction_history: deque[int] = deque(maxlen=history_len)
        self.prob_history: deque[np.ndarray] = deque(maxlen=history_len)

        self.last_timings_ms: dict[str, float] = {
            "yolo_ms": 0.0,
            "cls_ms": 0.0,
            "draw_ms": 0.0,
            "detector_total_ms": 0.0,
        }

    def _sync_if_cuda(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def detect_faces(self, frame):
        t0 = time.perf_counter()
        predict_kwargs = {
            "verbose": False,
            "conf": self.conf_threshold,
            "device": 0 if self.device.type == "cuda" else "cpu",
        }
        if self.target_class_id is not None:
            predict_kwargs["classes"] = [self.target_class_id]

        results = self.model(frame, **predict_kwargs)
        self._sync_if_cuda()
        self.last_timings_ms["yolo_ms"] = (time.perf_counter() - t0) * 1000.0

        candidates = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                area = max(0, x2 - x1) * max(0, y2 - y1)
                if area > 0:
                    candidates.append((area, (x1, y1, x2, y2)))

        if not candidates:
            return []
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [candidates[0][1]]

    def _predict_probs(self, gray_face: np.ndarray, model: torch.nn.Module) -> np.ndarray:
        target_w, target_h = GlobalValues.IMAGE_SIZE.value
        resized_face = cv2.resize(gray_face, (target_w, target_h), interpolation=cv2.INTER_AREA)
        normalized_face = resized_face.astype(np.float32) / 255.0
        tensor_face = (
            torch.from_numpy(normalized_face)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        tensor_face = (tensor_face - 0.5) / 0.5

        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor_face).float()
            probs = torch.softmax(logits, dim=1)
            if self.use_flip_tta:
                flipped = torch.flip(tensor_face, dims=[-1])
                probs_flip = torch.softmax(model(flipped).float(), dim=1)
                probs = 0.5 * (probs + probs_flip)
        self._sync_if_cuda()
        self.last_timings_ms["cls_ms"] += (time.perf_counter() - t0) * 1000.0

        return probs.squeeze(0).cpu().numpy()

    def arrange_face_frames(self, faces, frame, model):
        t_start = time.perf_counter()
        self.last_timings_ms["cls_ms"] = 0.0

        emotion_labels = GlobalValues.idx_to_emotion()
        current_time = time.monotonic()
        h, w, _ = frame.shape

        t_draw_start = time.perf_counter()
        draw_elapsed = 0.0

        for (x1, y1, x2, y2) in faces:
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width <= 0 or box_height <= 0:
                continue

            # Kişi kutusundan baş/yüz bölgesini dinamik oranla çıkar
            center_x = x1 + box_width // 2
            face_height = int(box_height * 0.65)
            face_half_w = int(face_height * 0.50)

            start_x = max(0, center_x - face_half_w)
            end_x = min(w, center_x + face_half_w)
            start_y = max(0, y1 + int(box_height * 0.03))
            end_y = min(h, start_y + face_height)

            face_crop = frame[start_y:end_y, start_x:end_x]
            if face_crop.size == 0:
                continue

            if current_time - self.last_update_time >= self.update_interval:
                draw_elapsed += (time.perf_counter() - t_draw_start) * 1000.0
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                probs = self._predict_probs(gray_face, model)
                pred_idx = int(np.argmax(probs))

                self.prediction_history.append(pred_idx)
                self.prob_history.append(probs)

                avg_probs = np.mean(np.stack(self.prob_history, axis=0), axis=0)
                counts = Counter(self.prediction_history)
                # Eşitlik durumunda ortalama olasılığı yüksek sınıfı seç
                smoothed_idx = max(counts.keys(), key=lambda c: (counts[c], float(avg_probs[c])))
                smoothed_conf = float(avg_probs[smoothed_idx])

                label_name = emotion_labels.get(smoothed_idx, str(smoothed_idx))
                self.cached_emotion_text = f"{label_name} ({smoothed_conf * 100.0:.1f}%)"
                self.last_update_time = current_time
                t_draw_start = time.perf_counter()

            cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            text_size = cv2.getTextSize(
                self.cached_emotion_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )[0]
            label_top = max(0, start_y - 30)
            cv2.rectangle(
                frame,
                (start_x, label_top),
                (start_x + text_size[0], start_y),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                frame,
                self.cached_emotion_text,
                (start_x, max(20, start_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )

        draw_elapsed += (time.perf_counter() - t_draw_start) * 1000.0
        self.last_timings_ms["draw_ms"] = draw_elapsed
        self.last_timings_ms["detector_total_ms"] = (time.perf_counter() - t_start) * 1000.0