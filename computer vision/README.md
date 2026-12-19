# Sanctuary Recon • Earth-838
Extract first. Windows with Python 3.11 or 3.12 installed: double-click Start.bat. First install needs internet and disk space for PyTorch. Open http://127.0.0.1:5052 in a WebGL-enabled desktop browser. Stop the server with Ctrl+C. The city uses local Three.js. No API key needed.

Manual start from Recon:
    python -m pip install -r requirements.txt
    python app.py

For a quick replay-only server install Flask alone with python -m pip install Flask then python app.py. Live model scans need all dependencies.

## Demo
Open Drone POV. Click Run YOLO live to process the original JPEG on CPU. The default validation photo has 16 labeled people. The pretrained model returned 10 boxes in testing. Some may be false positives. Switch to Satellite for precise quadrant placement, then drag in 360° orbital and scroll to zoom. Patrol changes the observation every 5.5 seconds. Frames show independent sites, not a continuous video. Count each snapshot separately. Each live scan pauses Patrol.
Export JSON includes box IDs, confidence, pixel boxes [left,top,right,bottom], pixel centres, simulated coordinates and zone summaries. The example file is from a test run. Replay results were generated with YOLOv8n at 1280, confidence 0.30 and class 0. To regenerate them, move static/predictions.json aside and run python inference.py before restarting.

## Local integration
The browser posts {"frame":"val/0000346_03921_d_0000366.jpg","live":true} to /api/scan. GET /api/frames lists allowed keys. The same Flask process acts as central command and stores only the latest scan in memory. Use one operator tab. No external server receives data. A teammate on the same computer can use:
    import requests
    base='http://127.0.0.1:5052/api'
    requests.post(base+'/risk',json={'A1':0.31,'A2':0.9,'B1':0.5,'B2':0.2}).raise_for_status()
    snapshot=requests.get(base+'/command').json()
    print(snapshot['zones'] if snapshot else 'Waiting for scan')
Risk updates replace the illustrative defaults until restart. Refresh delay up to two seconds. The score = count × risk is a demo sorting rule only. No risk model, rescue dispatch or live drone control is included.

## Scope
The moving quadcopter demonstrates a patrol. Its pose does not generate the recorded photos. All points use x=400*centre_x/width, y=400*centre_y/height. A1 NW, A2 NE, B1 SW, B2 SE. This 2×2 scheme replaces the earlier 4×4 grid. Zone coordinates are mean marker positions or null. Pin overlays indicate image-relative locations only. No georegistration, tracking, injury assessment or safe-zone certification. The pretrained model missed many small people in the earlier benchmark. Never use for operational decisions.
500 original JPEGs from Sanctuary Aerial 500, derived from VisDrone2019-DET by AISKYEYE, Tianjin University. https://github.com/VisDrone/VisDrone-Dataset
Ultralytics YOLOv8n weights, AGPL-3.0, see LICENSE and https://github.com/ultralytics/ultralytics . Three.js r160, MIT, see THREE-LICENSE. Check source terms before redistribution.
