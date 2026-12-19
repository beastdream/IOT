"""Generate an explicitly labeled synthetic smoke-test video; not accuracy ground truth."""
from pathlib import Path
import cv2
import numpy as np
root=Path(__file__).resolve().parents[1]
path=root/'data'/'synthetic-smoke.avi'
path.parent.mkdir(exist_ok=True)
writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),30,(640,480))
if not writer.isOpened(): raise SystemExit('Video encoder unavailable')
for i in range(90):
    image=np.zeros((480,640,3),np.uint8)
    cv2.putText(image,'SYNTHETIC TEST - NOT ACCURACY DATA',(30,220),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1)
    cv2.circle(image,(50+i*5,300),20,(30,150,220),-1)
    writer.write(image)
writer.release()
print(path)
