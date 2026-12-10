### non used code
import cv2
import numpy as np
import cvzone
from paddleocr import PaddleOCR
from ultralytics import YOLO

model = YOLO("best (1).pt")

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)

cap = cv2.VideoCapture("nr.mp4")
area = np.array([(124, 339), (127, 451), (485, 440), (460, 328)], np.int32)


def perform_ocr(image, min_score=0.5):
    results = ocr.predict(image)
    if not results:
        return ""

    texts = results[0]["rec_texts"]
    scores = results[0]["rec_scores"]
    return "".join(t for t, s in zip(texts, scores) if s >= min_score)


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 500))
    clean = frame.copy()  # crop from this, with no drawings on it
    result = model.predict(frame, verbose=False)[0]

    for box in result.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if cv2.pointPolygonTest(area, (cx, cy), False) < 0:
            continue

        crop = clean[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))

        text = perform_ocr(crop)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        if text:
            cvzone.putTextRect(frame, text, (cx - 50, cy - 30), 1, 2)

    cv2.polylines(frame, [area], True, (0, 255, 0), 2)  # shows the detection zone
    cv2.imshow("frame", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()