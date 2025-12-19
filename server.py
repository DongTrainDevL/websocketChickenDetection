import cv2
from inference_sdk import InferenceHTTPClient 
import numpy as np
from ultralytics import YOLO
import os
import time
import base64
import asyncio
import socketio
import requests 
from datetime import datetime
from zoneinfo import ZoneInfo 
import pytz
import httpx

sio = socketio.AsyncClient()
client = InferenceHTTPClient(
    api_key="86OlAwsdbNJi9B662Pct",
    api_url="http://localhost:9001")

@sio.event
async def connect():
    print("Connected to Socket.IO server")
    await sio.emit("joinRoom", "disney")
    await asyncio.sleep(0.1)  # เพิ่ม delay เล็กน้อย

@sio.event
async def disconnect():
    print("Disconnected from server")


# model = YOLO("yolov8n.pt")
RTSP_URL = "rtsp://192.168.1.168?tcp&buffer_size=1024000&stimeout=5000000"

# RTSP_URL = "rtsp://192.168.2.168?tcp&buffer_size=1024000&stimeout=5000000"
# RTSP_URL = "rtsp://192.168.1.168?tcp&buffer_size=1024000&stimeout=5000000"
# RTSP_URL = "rtsp://192.168.1.168?tcp&buffer_size=1024000&stimeout=5000000"
# RTSP_URL = "rtsp://192.168.1.168?tcp&buffer_size=1024000&stimeout=5000000"
# RTSP_URL = "rtsp://user:pass@192.168.1.168:554"


async def sendTemp(temp):
    URL = "http://localhost:3000/api/config"
    payload = {"temp": temp}
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(URL, json=payload, timeout=5)

            if res.status_code == 200:
                data = res.json()
                print("Server OK:", data)
            else:
                print("Server responded with error:", res.status_code)
    except httpx.RequestError as e:
        print("Connection error:", e)


async def send_frames():
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    last_temp_send = 0
    last_frame_send = 0
    last_infer_time = 0

    temp_interval = 2        # ส่ง temp ทุก 2 วิ
    frame_interval = 0.1     # ส่งภาพ 10 FPS
    infer_interval = 0.2     # infer 5 FPS

    tz = pytz.timezone("Asia/Bangkok")
    latest_temp = 32.5

    loop = asyncio.get_running_loop()

    while True:
        try:
            if not cap.isOpened():
                print("Cannot open RTSP stream, retrying...")
                cap.release()
                await asyncio.sleep(3)
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

            #  เคลียร์ buffer เก่า
            for _ in range(3):
                cap.grab()

            ret, frame = cap.retrieve()
            if not ret or frame is None:
                print("Frame read failed, reconnecting...")
                cap.release()
                await asyncio.sleep(2)
                cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue

        except Exception as e:
            print("Camera error:", e)
            cap.release()
            await asyncio.sleep(3)
            cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue

        
        results = None
        now = time.time()
        if now - last_infer_time >= infer_interval:
            try:
                results = await loop.run_in_executor(
                    None,
                    lambda: client.infer(frame, model_id="chicken-4xcf0/2")
                )
                last_infer_time = now
            except Exception as e:
                print("Inference error:", e)

        annotated = frame.copy()
        frame_h, frame_w = frame.shape[:2]

        if results and "predictions" in results:
            for pred in results["predictions"]:
                cx, cy = int(pred["x"]), int(pred["y"])
                bw, bh = int(pred["width"]), int(pred["height"])

                xmin = max(0, int(cx - bw / 2))
                ymin = max(0, int(cy - bh / 2))
                xmax = min(frame_w - 1, int(cx + bw / 2))
                ymax = min(frame_h - 1, int(cy + bh / 2))

                cv2.rectangle(annotated, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.putText(
                    annotated,
                    pred["class"],
                    (xmin, max(20, ymin - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        
        if now - last_temp_send >= temp_interval:
            try:
                await sendTemp(latest_temp)
                last_temp_send = now
                print("Temp sent:", latest_temp, "|", datetime.fromtimestamp(now, tz))
            except Exception as e:
                print("sendTemp failed:", e)

        
        if now - last_frame_send >= frame_interval:
            try:
                success, buffer = cv2.imencode(
                    ".jpg", annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 20]
                )
                if success:
                    jpg_as_text = base64.b64encode(buffer).decode("utf-8")
                    await sio.emit("sendImage", jpg_as_text)
                    # เขียนส่งไปที่ flutter 

                last_frame_send = now
            except Exception as e:
                print("sendImage failed:", e)
        await asyncio.sleep(0.005)
        

async def main():
    await sio.connect("http://localhost:3001")
    print("Connected to WebSocket server")
    await send_frames()
    await sio.disconnect()
    print("Disconnected")
asyncio.run(main())


"""
cls: tensor([75.])
conf: tensor([0.6618])
data: tensor([[1.5946e+02, 1.9686e+00, 1.2783e+03, 1.0228e+03, 6.6178e-01, 7.5000e+01]])
id: None
is_track: False
orig_shape: (1024, 1280)
shape: torch.Size([1, 6])
xywh: tensor([[ 718.8605,  512.3655, 1118.8019, 1020.7937]])
xywhn: tensor([[0.5616, 0.5004, 0.8741, 0.9969]])
xyxy: tensor([[ 159.4596,    1.9686, 1278.2615, 1022.7623]])
xyxyn: tensor([[0.1246, 0.0019, 0.9986, 0.9988]])



# cv2.imshow("Thermal Chicken Detect", annotated_frame)
# annotated_small = cv2.resize(annotated_frame, (320, 240)) 
#  เขียนแบบ lamda funcation 

# max_red_pixel = max(obj_pixels, key=lambda p: p[0])



"""









