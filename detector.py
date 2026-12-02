import time
from collections import deque
import cv2
import torch
from ultralytics import YOLO
from enums.config import GlobalValues


class FaceDetector:
    def __init__(
        self,
        model_path=GlobalValues.YOLO_MODEL_PATH.value,
        target_class_id=0,
        conf_threshold=0.7,
    ):
        self.model = YOLO(model_path)
        self.target_class_id = target_class_id
        self.conf_threshold = conf_threshold
        self.last_update_time = 0
        self.cached_emotion_text = "Analyzing..."
        self.update_interval = 0.1
        self.prediction_history = deque(maxlen=5)
        
    def detect_faces(self, frame):
        predict_kwargs = {
            "verbose": False,
            "conf": self.conf_threshold,
        }
        if self.target_class_id is not None:
            predict_kwargs["classes"] = [self.target_class_id]
        results = self.model(frame, **predict_kwargs)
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

    def arrange_face_frames(self, faces, frame, model):
        device = GlobalValues.DEVICE.value
        emotion_labels = GlobalValues.idx_to_emotion()
        current_time = time.time()
        h, w, _ = frame.shape

        for (x1, y1, x2, y2) in faces:
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width <= 0 or box_height <= 0:
                continue

            # Kişi kutusundan baş/yüz bölgesini dinamik oranla çıkar
            center_x = x1 + box_width // 2
            face_height = int(box_height * 0.65)
            face_half_w = int(face_height * 0.50)

            startX = max(0, center_x - face_half_w)
            endX = min(w, center_x + face_half_w)
            startY = max(0, y1 + int(box_height * 0.03))
            endY = min(h, startY + face_height)

            face_crop = frame[startY:endY, startX:endX]
            if face_crop.size == 0:
                continue

            if current_time - self.last_update_time >= self.update_interval:
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                resized_face = cv2.resize(gray_face, GlobalValues.IMAGE_SIZE.value)
                normalized_face = resized_face / 255.0
                tensor_face = (
                    torch.tensor(normalized_face, dtype=torch.float32)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )
                tensor_face = (tensor_face - 0.5) / 0.5

                with torch.no_grad():
                    outputs = model(tensor_face)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, dim=1)

                self.prediction_history.append(predicted_idx.item())
                smoothed_idx = max(
                    set(self.prediction_history),
                    key=self.prediction_history.count,
                )
                self.cached_emotion_text = (
                    f"{emotion_labels[smoothed_idx]} ({confidence.item() * 100:.1f}%)"
                )
                self.last_update_time = current_time

            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            text_size = cv2.getTextSize(
                self.cached_emotion_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )[0]
            label_top = max(0, startY - 30)
            cv2.rectangle(
                frame,
                (startX, label_top),
                (startX + text_size[0], startY),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                frame,
                self.cached_emotion_text,
                (startX, max(20, startY - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )