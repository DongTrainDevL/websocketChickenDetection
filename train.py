import cv2
import numpy as np
import os
import time
import base64
import asyncio


class YOLODetector:
    def __init__(self, cfg_path, weights_path, names_path , conf_thresh=0.1, nms_thresh=0.4):
        self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path,)
        if names_path :
            with open(names_path, "r") as f:
                self.classes = [line.strip() for line in f.readlines()]
                print(f'check set fiel in model : {self.classes}')
        else:
            self.classes = None

        # ไม่มี .names ดังนั้น self.classes จะใช้เป็นตัวเลข
        layer_names = self.net.getLayerNames()
        self.output_layers = [
            layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()
        ]
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.classes = names_path

    def detect(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255, (416, 416), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        # print('outputs : ', outputs)
        boxes, confidences, class_ids = [], [], []
        for output in outputs:
            for det in output:
                obj_conf = det[4]
                scores = det[5:]
                class_id = np.argmax(scores)
                class_conf = scores[class_id]
                confidence = obj_conf * class_conf
                if confidence > self.conf_thresh:
                    cx, cy, w_box, h_box = det[0:4]
                    cx, cy, w_box, h_box = (
                        int(cx * w),
                        int(cy * h),
                        int(w_box * w),
                        int(h_box * h),
                    )
                    x, y = int(cx - w_box / 2), int(cy - h_box / 2)
                    boxes.append([x, y, w_box, h_box])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
                # else:
                #     print('end to condition ')

        indexes = cv2.dnn.NMSBoxes(
            boxes, confidences, self.conf_thresh, self.nms_thresh
        )

        results = []
        if len(indexes):
            for i in indexes.flatten():
                results.append(
                    {
                        "box": boxes[i],
                        "confidence": confidences[i],
                        # ถ้าไม่มี names ให้ใช้ class_id เป็นตัวเลข
                        "class": class_ids[i],
                    }
                )
        return results


detector = YOLODetector("model/tiny/yolov3-tiny.cfg","model/tiny/yolov3-tiny.weights", "model/tiny/openimages.names")
# detector = YOLODetector("model/train/test.cfg", "model/train/train.weights")
url = "rtsp://192.168.1.168"
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    height, width = frame.shape[:2]  # index 1
    results = detector.detect(frame)
    # print('result frame camera : ', results)
    #วาดกล่อง
    for r in results:
        x, y, w_box, h_box = r['box']
        class_id = int(r["class"])
        confidence = r['confidence']

        if detector.classes and class_id < len(detector.classes):
            label = detector.classes[class_id]
        else:
            # label = f"class {class_id}"
            label = "Not found"

        cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0,255,0), 2)
        cv2.putText(
            frame,
            f"{label} {confidence:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )
        print("result create box:", r)

    cv2.imshow("YOLO Webcam", frame)

    # ESC to quit
    if cv2.waitKey(1) & 0xFF == 27:
        break
    # await asyncio.sleep(1)  # เพิ่ม delay เล็ก

cap.release()
cv2.destroyAllWindows()

