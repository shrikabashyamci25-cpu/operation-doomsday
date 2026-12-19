from pathlib import Path
import json,os
from threading import Lock
ROOT=Path(__file__).resolve().parent
STATIC=ROOT/'static'
model=None
lock=Lock()

def infer(path):
    global model
    with lock:
        if model is None:
            from ultralytics import YOLO
            import torch
            torch.set_num_threads(min(5,os.cpu_count() or 1))
            model=YOLO(str(ROOT/'yolov8n.pt'))
        p=model.predict(str(path),classes=[0],conf=.30,imgsz=1280,verbose=False,device='cpu')[0]
        h,w=p.orig_shape
        return dict(width=w,height=h,boxes=[[round(x,2),round(y,2),round(r,2),round(b,2),round(c,5)] for x,y,r,b,c,_ in p.boxes.data.cpu().tolist()])

if __name__=='__main__':
    file=STATIC/'predictions.json'
    data=json.loads(file.read_text()) if file.exists() else {}
    for split in ['val','test','train']:
        for path in sorted((STATIC/'images'/split).glob('*.jpg')):
            key=split+'/'+path.name
            if key in data:continue
            data[key]=infer(path)
            if len(data)%20==0:
                print(len(data),flush=True)
                file.write_text(json.dumps(data,separators=(',',':')))
    file.write_text(json.dumps(data,separators=(',',':')))
