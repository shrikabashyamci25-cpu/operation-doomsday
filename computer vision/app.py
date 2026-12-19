"""Local command server. Every new scan replaces the previous snapshot."""
from flask import Flask, request, jsonify,send_from_directory
from inference import STATIC, infer
from datetime import datetime,timezone
from threading import RLock
import json,math,os

app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=16384
frames=json.loads((STATIC/'predictions.json').read_text())
state=RLock()
risk=dict(A1=.94,A2=.72,B1=.18,B2=.89)
latest=None
sequence=0

def fuse():
    for zone in latest['zones']:
        z=zone['zone_id']
        zone.update(risk_score=risk[z],priority_score=round(risk[z]*zone['people_detected'],3))
    latest['priority_order']=[z['zone_id'] for z in sorted(latest['zones'],key=lambda z:-z['priority_score']) if z['people_detected']]
    latest['risk_source']=risk_source

risk_source='simulated'
def report(key,p,mode):
    global latest,sequence
    people=[]
    for i,(l,t,r,b,c) in enumerate(p['boxes']):
        u=(l+r)/2/p['width']
        v=(t+b)/2/p['height']
        z=('A' if v<.5 else 'B')+('1' if u<.5 else '2')
        people.append(dict(id=i+1,zone_id=z,bbox_px=[l,t,r,b],center_px=[round((l+r)/2,2),round((t+b)/2,2)],confidence=c,coordinates=[round(u*400,3),round(v*400,3)]))
    zones=[]
    for z in risk:
        group=[d for d in people if d['zone_id']==z]
        n=len(group)
        zones.append(dict(universe='Earth-838',drone_id='DRONE_01',zone_id=z,people_detected=n,
            coordinates=[round(sum(d['coordinates'][i] for d in group)/n,2) for i in range(2)] if n else None,
            average_confidence=round(sum(d['confidence'] for d in group)/n,4) if n else None))
    sequence+=1
    latest=dict(universe='Earth-838',drone_id='DRONE_01',scan_id=sequence,observed_at=datetime.now(timezone.utc).isoformat(),frame=key,mode=mode,
      model='COCO YOLOv8n / 1280 / conf 0.30',mapping='simulated 400x400 XY, origin NW, +Y south. Zone coordinates are detection centroids.',
      width=p['width'],height=p['height'],people_detected=len(people),detections=people,zones=zones)
    fuse()
    return jsonify(latest)

@app.get('/')
def home():return send_from_directory(STATIC,'index.html')

@app.get('/api/frames')
def catalog():return jsonify(list(frames))

@app.post('/api/scan')
def scan():
    data=request.get_json(silent=True)
    if not isinstance(data,dict) or not isinstance(data.get('frame'),str) or data['frame'] not in frames:return jsonify(error='Unknown frame'),400
    key=data['frame']
    live=data.get('live') is True
    try:p=infer(STATIC/'images'/key) if live else frames[key]
    except Exception:
        app.logger.exception('Inference failed')
        return jsonify(error='Live scan unavailable. Check dependencies or use replay.'),503
    with state:return report(key,p,'live inference' if live else 'cached inference')

@app.get('/api/command')
def command():
    with state:return jsonify(latest)

@app.post('/api/risk')
def update():
    global risk_source
    d=request.get_json(silent=True)
    if not isinstance(d,dict) or set(d)!=set(risk) or any(type(x) not in (int,float) or not 0<=x<=1 for x in d.values()):return jsonify(error='Send A1,A2,B1,B2 numeric scores from 0 to 1'),400
    with state:
        risk.update(d)
        risk_source='external'
        if latest:fuse()
        return jsonify(latest)

@app.get('/displaced')
def displaced():
    """Round 3 Zero Hour: displaced population from cv/zero_hour.py (runs it if no output yet)."""
    cv_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'cv')
    out=os.path.join(cv_dir,'outputs')
    try:
        if not os.path.isfile(os.path.join(out,'displaced_population.json')):
            import importlib.util
            spec=importlib.util.spec_from_file_location('cv_zero_hour',os.path.join(cv_dir,'zero_hour.py'))
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            mod.run_zero_hour(request.args.get('sanctuary','wakanda'))
        data={}
        for key,name in (('displaced','displaced_population.json'),('meta','displaced_meta.json'),('shelter_density','shelter_density.json')):
            path=os.path.join(out,name)
            data[key]=json.load(open(path,encoding='utf-8')) if os.path.isfile(path) else None
        return jsonify(data)
    except Exception as e:
        app.logger.exception('Zero Hour CV failed')
        return jsonify(error=f'{type(e).__name__}: {e}'),500

if __name__=='__main__':
    app.run(host='127.0.0.1',port=5052)
