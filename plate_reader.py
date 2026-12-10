"""Detection and OCR logic. No Streamlit code here."""
import cv2
import cvzone
import numpy as np
from paddleocr import PaddleOCR
from ultralytics import YOLO

AREA = np.array([(124, 339), (127, 451), (485, 440), (460, 328)], np.int32)


class PlateReader:
    def __init__(self, model_path="best (1).pt"):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.ocr = PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def read_plate(self, image, box, min_score):
        x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return ""
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))
        results = self.ocr.predict(crop)
        if not results:
            return ""
        texts = results[0]["rec_texts"]
        scores = results[0]["rec_scores"]
        return "".join(t for t, s in zip(texts, scores) if s >= min_score)

    @staticmethod
    def draw_plate(frame, box, text):
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        if text:
            cvzone.putTextRect(frame, text, (x1, max(y1 - 10, 20)), 1, 2)

    def process_image(self, image, min_score=0.8):
        """Returns (annotated image, list of plate texts)."""
        result = self.model.predict(image, verbose=False)[0]
        output = image.copy()
        plates = []

        for xyxy in result.boxes.xyxy.cpu().numpy():
            box = tuple(map(int, xyxy))
            text = self.read_plate(image, box, min_score)
            self.draw_plate(output, box, text)
            if text:
                plates.append(text)

        return output, plates

    def process_video(self, path, min_score=0.8, skip=3, use_area=False):
        """Yields (annotated frame, progress 0-1, {car_id: plate})."""
        tracker = YOLO(self.model_path)  # new model, so car IDs start fresh
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        plates, last_try = {}, {}
        count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                count += 1
                if count % skip != 0:
                    continue

                frame = cv2.resize(frame, (1020, 500))
                clean = frame.copy()
                result = tracker.track(frame, persist=True, imgsz=480, verbose=False)[0]

                if result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    ids = result.boxes.id.int().cpu().tolist()

                    for xyxy, track_id in zip(boxes, ids):
                        box = tuple(map(int, xyxy))
                        center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
                        if use_area and cv2.pointPolygonTest(AREA, center, False) < 0:
                            continue

                        if track_id not in plates and count - last_try.get(track_id, -100) >= 15:
                            last_try[track_id] = count
                            text = self.read_plate(clean, box, min_score)
                            if text:
                                plates[track_id] = text

                        self.draw_plate(frame, box, plates.get(track_id, ""))

                if use_area:
                    cv2.polylines(frame, [AREA], True, (0, 255, 0), 2)

                progress = min(count / total, 1.0) if total > 0 else 0.0
                yield frame, progress, plates
        finally:
            cap.release()