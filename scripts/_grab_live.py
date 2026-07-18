import re
import cv2

env = open("/etc/yolo-stream.env").read()
url = re.search(r"YOLO_RTSP_URL=(.+)", env).group(1).strip()
cap = cv2.VideoCapture(url)
ok, frame = cap.read()
cap.release()
print("ok", ok, None if not ok else frame.shape)
assert ok
cv2.imwrite("/tmp/road_live_now.jpg", frame)
print("wrote /tmp/road_live_now.jpg")
