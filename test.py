import cv2
import time
import os
from getpass import getpass
from urllib.parse import quote
from pathlib import Path
from PIL import Image
from IPython.display import display

# Thông tin camera
HOST = os.environ.get("RTSP_HOST") or input("RTSP host: ").strip()
if not HOST:
    raise SystemExit("RTSP_HOST is required")
PORT = 554
USERNAME = os.environ.get("RTSP_USERNAME") or input("RTSP username: ").strip()
PASSWORD = os.environ.get("RTSP_PASSWORD") or getpass("RTSP password: ")
STREAM_PATH = input("Đường dẫn stream (Enter nếu chưa biết): ").strip()

# Thư mục output
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "camera_capture.jpg"

# Tạo RTSP URL
user = quote(USERNAME, safe="")
password = quote(PASSWORD, safe="")
path = STREAM_PATH.lstrip("/")

url = f"rtsp://{user}:{password}@{HOST}:{PORT}/"
if path:
    url += path

print(f"Đang kiểm tra RTSP tại {HOST}:{PORT} ...")

cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

try:
    if not cap.isOpened():
        print("❌ Không mở được luồng RTSP.")
    else:
        frame = None

        for _ in range(15):
            ok, img = cap.read()

            if ok and img is not None:
                frame = img
                break

            time.sleep(0.5)

        if frame is not None:
            print(f"✅ Nhận ảnh thành công: {frame.shape[1]}x{frame.shape[0]}")

            # Lưu ảnh vào output
            if cv2.imwrite(str(OUTPUT_FILE), frame):
                print(f"✅ Đã lưu ảnh tại: {OUTPUT_FILE.resolve()}")
            else:
                print("❌ Không thể lưu ảnh.")

            # Hiển thị ảnh
            display(Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ))
        else:
            print("❌ Kết nối được nhưng không nhận được ảnh.")
finally:
    cap.release()