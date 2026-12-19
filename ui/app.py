"""Serve local simulations, or export a read-only replay for static hosting."""
from flask import Flask, jsonify, request, send_from_directory
from engine import (FRAMES, PHOTOS, Mission, forecast, detect, copy, json, Path)
import sys, shutil
app=Flask(__name__,static_folder='dist',static_url_path='')

def catalog(keys,local):
    f=forecast()
    return dict(local=local,keys=keys,metrics=f.metrics,names=f.features,
                ranges=f.ranges,initial=f.get(0))

def run(key,live):
    scan=detect(key,live)
    sim=Mission(scan)
    before=sim.approach()
    branches=[copy.deepcopy(sim).relocate(i) for i in range(3)]
    last=max(b['frames'][-1]['tick'] for b in branches)
    return dict(scan=scan,before=before,branches=branches,
                features=[forecast().get(i)['features'] for i in range(last+1)])

@app.get('/')
def index():
    return app.send_static_file('index.html')

@app.get('/api/catalog.json')
def info():
    return jsonify(catalog(FRAMES,True))

@app.get('/api/photo/<int:i>.jpg')
def photo(i):
    if i>=len(FRAMES):
        return 'Unknown image',404
    return send_from_directory(PHOTOS,FRAMES[i])

@app.get('/api/run/<int:i>.json')
def simulate(i):
    if i>=len(FRAMES):
        return 'Unknown image',404
    live=request.args.get('live')=='1'
    try:
        return jsonify(run(FRAMES[i],live))
    except Exception:
        app.logger.exception('Mission failed')
        return jsonify(error='Live inference failed. Check the YOLO installation and weights.' if live else 'Simulation failed. Check the server log.'),503

def export(folder):
    api=Path(folder)/'api'
    for name in ['photo','run']:
        (api/name).mkdir(exist_ok=True,parents=True)
    keys=FRAMES[:4]
    (api/'catalog.json').write_text(json.dumps(catalog(keys,False)))
    for i,k in enumerate(keys):
        shutil.copyfile(PHOTOS/k,api/f'photo/{i}.jpg')
        (api/f'run/{i}.json').write_text(json.dumps(run(k,False),separators=(',',':')))

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--export':
        export(sys.argv[2])
    else:
        app.run(host='127.0.0.1',port=5055,debug=False)
