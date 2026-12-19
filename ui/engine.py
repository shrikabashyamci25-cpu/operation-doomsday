"""Mission coordinator. No global Flask service or background poller required."""
import sys, json, copy, base64, time
from pathlib import Path
from collections import Counter
from functools import lru_cache
from threading import RLock

ROOT = Path(__file__).resolve().parents[1]
CV = ROOT / 'computer vision'
sys.path[:0] = [str(ROOT / folder) for folder in ('robotics', 'aiml', 'computer vision')]
import risk_model as ml
from swarm import SwarmController
from config import SANCTUARY
from world import World
from inference import infer

PHOTOS = CV / 'static/images'
CACHE = json.loads((CV/'static/predictions.json').read_text())
DEFAULT = 'val/0000069_00713_d_0000003.jpg'
FRAMES = sorted([k for k in CACHE if (PHOTOS/k).is_file()], key=lambda k: (k != DEFAULT, k))
SHELTERS = [
    ('Atlas', 616, (14,3), [17,16,18,14]),
    ('Beacon', 10005, (13,11), [15,12,14,16]),
    ('Meridian', 1610, (5,7), [10,12,10,11])]
INJURY = {'A1':.4,'A2':.2,'B1':.1,'B2':.3,'Haven':.35}
RESIDENTS = 16
RESERVE = 36
POLICY = ['Continue extraction','Redirect resources','Split resources']
SHIELD = [0,14,6]
HUB = (18,7)
lock = RLock()

def detect(key, live=False):
    if key not in FRAMES:
        raise ValueError('Unknown photograph')
    if not live:
        return to_scan(key, CACHE[key], False)
    t = time.perf_counter()
    data = infer(PHOTOS / key)
    return to_scan(key, data, True, (time.perf_counter()-t)*1000)

def detect_file(path, name):
    """Live YOLOv8n on any image (uploads). Same scan structure as detect()."""
    t = time.perf_counter()
    data = infer(Path(path))
    return to_scan(name, data, True, (time.perf_counter()-t)*1000)

def to_scan(key, data, live, ms=None):
    people = []
    for l,t,r,b,conf in data['boxes']:
        u,v = (l+r)/2/data['width'], (t+b)/2/data['height']
        x,y = max(0,min(19,int(20*u))), max(0,min(14,int(15*v)))
        area = ('A' if v<.5 else 'B') + ('1' if u<.5 else '2')
        people.append(dict(x=x,y=y,zone=area,confidence=conf,box=[l,t,r,b]))
    scan = dict(key=key,width=data['width'],height=data['height'],people=people,
                mode='Live YOLOv8n' if live else 'Cached YOLOv8n')
    if ms is not None:
        scan['inference_ms'] = round(ms)
    return scan

class Forecast:
    """Seeded per-tick predictions shared by counterfactual runs."""
    def __init__(self):
        model,self.metrics = ml.train(save=False,verbose=False)
        model.n_jobs = 1
        self.features = ml.feature_names()
        config=copy.deepcopy(ml.CONFIG)
        config["tick"].update(step_frac=.009,spread_frac=.003,time_step=.4)
        self.world = ml.ZoneWorld(cfg=config,bundle={"model":model,"features":self.features})
        self.frames = []
        self.ranges = [list(map(float,p)) for p in zip(self.world.low,self.world.high)]

    def get(self, tick):
        with lock:
            w = self.world
            while len(self.frames)<=tick:
                if self.frames:
                    w.tick()
                values = ((w.values-w.low)/(w.high-w.low)*255).round().astype('uint8')
                self.frames.append(dict(risk=''.join(map(str,w.risk)),
                    features=base64.b64encode(values.tobytes()).decode()))
            return self.frames[tick]

@lru_cache(maxsize=1)
def forecast():
    return Forecast()

def cell(pos):
    return pos[1]*20+pos[0]

class Legion(SwarmController):
    def _path(self,start,goal):
        # Override the base simulator's exception for blocked destinations.
        if self.world.zone(*goal).risk == 'collapsing':
            return []
        return super()._path(start,goal)

def allocate(grouped, policy):
    """One complete kit per placement. First cover each populated origin once."""
    zones=[]
    for name,world,pos,stock in SHELTERS:
        limit = [0,10,4][policy] if world==1610 else min(stock)
        zones.append(dict(name=name,world=world,pos=pos,stock=stock,slots=min(limit,*stock),
                          reserved=0,used=0,origins={}))
    energy=RESERVE-SHIELD[policy]
    remaining=min(energy,sum(z['slots'] for z in zones))
    groups=[]
    for name,persons in grouped.items():
        severity=sum(p['severity'] for p in persons)/len(persons)
        score=len(persons)*severity*(1+INJURY[name])
        bias=[.55,2,1][policy] if name=='Haven' else 1
        groups.append(dict(name=name,n=len(persons),severity=round(severity,3),ratio=INJURY[name],
                           score=round(score,3),weight=round(score*bias,3),quota=0,served=0))
    for g in sorted(groups,key=lambda a:-a['weight']):
        if remaining:
            g['quota']+=1
            remaining-=1
    while remaining:
        feasible=[g for g in groups if g['quota']<g['n']]
        if not feasible:
            break
        best=max(feasible,key=lambda g:g['weight']/(1+g['quota']))
        best['quota']+=1
        remaining-=1
    return dict(policy=POLICY[policy],stability=[0,82,46][policy],shield=SHIELD[policy],
                energy=energy,groups=groups,zones=zones,planned=sum(g['quota'] for g in groups),
                total=sum(g['n'] for g in groups))

class Mission:
    def __init__(self,scan):
        self.scan=scan
        self.tick=0
        self.closed=False
        self.world=World()
        self.world.spawn_drones()
        self.swarm=Legion(self.world,seed=42)
        self.swarm.capacity=2
        self.swarm.speed=2
        self.set_risk()
        targets=[]
        for p in scan['people']:
            pos=(p['x'],p['y'])
            if self.world.zone(*pos).risk=='collapsing':
                pos=self.swarm._nearest_open_cell(pos)
            targets.append(dict(x=pos[0],y=pos[1],priority=self.severity(pos)*(1+INJURY[p['zone']])))
        self.world.load_survivors(targets)
        self.swarm.assign_targets()

    def severity(self,pos):
        return [0.3,.7,1][int(self.risk[cell(pos)])]

    def set_risk(self):
        risk=list(forecast().get(self.tick)['risk'])
        # Fixed incident inputs override the model at protected gates only.
        for pos in ([SANCTUARY] if not self.closed else self.swarm.sanctuaries):
            risk[cell(pos)]='0'
        if self.closed:
            risk[cell(SANCTUARY)]='2'
            risk[cell(HUB)]='0'
        self.risk=''.join(risk)
        for i,z in enumerate(self.world.zones()):
            z.risk=ml.LABELS[int(risk[i])]

    def snapshot(self,waiting,safe):
        drones=[dict(id=d.id,x=d.x,y=d.y,path=[cell(p) for p in d.path],
                     cargo=d.carrying,status=d.status,target=d.target_survivor)
                for d in self.world.drones]
        return dict(tick=self.tick,risk=self.risk,drones=drones,safe=safe,
                    waiting=dict(Counter(cell(p) for p in waiting)),
                    replans=self.swarm.stats['replans'],
                    arrivals=[z['used'] for z in self.plan['zones']] if self.closed else [])

    def approach(self):
        frames=[]
        s=self.swarm
        limit=min(6,len(self.scan['people']),48-RESIDENTS)
        while True:
            waiting=[(p.x,p.y) for p in self.world.survivors if not p.rescued]
            frames.append(self.snapshot(waiting,s.rescued_count()))
            if s.rescued_count()>=limit or self.tick>=60:
                break
            self.tick+=1
            self.set_risk()
            s._evacuate({(z.x,z.y) for z in self.world.zones() if z.risk=='collapsing'})
            s._reroute_all('risk update')
            s.step()
        return frames

    def collapse(self,policy):
        s=self.swarm
        # Offload inbound passengers at current pickup coordinates before redispatch.
        aboard={sid:(d.x,d.y) for d in self.world.drones for sid in s._cargo[d.id]}
        grouped={}
        def add(origin,pos,idx):
            grouped.setdefault(origin,[]).append(dict(origin=origin,pos=pos,id=idx,
                severity=1 if origin=='Haven' else self.severity(pos)))
        for i in range(RESIDENTS):
            add('Haven',HUB,len(self.scan['people'])+i)
        for p in self.world.survivors:
            if p.delivered:
                add('Haven',HUB,p.id)
            else:
                add(self.scan['people'][p.id]['zone'],aboard.get(p.id,(p.x,p.y)),p.id)
        self.plan=allocate(grouped,policy)
        self.closed=True
        self.tick+=1
        for d in self.world.drones:
            if d.path:
                s._counters['replans']+=1
            s._set_idle(d)
            d.carrying=0
            s._cargo[d.id]=[]
        self.world.survivors=[]
        homes=[list(z['pos']) for z in self.plan['zones'] if z['slots']]
        s.crisis_custom(dict(blocked_sanctuary=True,new_sanctuary=homes,collapse_cells=[list(SANCTUARY)]))
        self.set_risk()
        self.jobs={}
        self.pending=[]
        self.excess=[]
        for group in self.plan['groups']:
            people=sorted(grouped[group['name']],key=lambda p:-p['severity'])
            self.pending.extend(people[:group['quota']])
            self.excess.extend(people[group['quota']:])
        self.weights={g['name']:g['weight']/g['n'] for g in self.plan['groups']}

    def dispatch(self,d):
        here=(d.x,d.y)
        options=[]
        for p in self.pending:
            path=self.swarm._path(here,p['pos'])
            if path or here==p['pos']:
                options.append((self.weights[p['origin']]/(len(path)+1),p,path))
        for _,p,path in sorted(options,key=lambda a:-a[0]):
            available=[]
            for z in self.plan['zones']:
                if z['reserved']>=z['slots']:
                    continue
                route=self.swarm._path(p['pos'],z['pos'])
                if route or p['pos']==z['pos']:
                    available.append((len(route),z))
            if available:
                z=min(available,key=lambda a:a[0])[1]
                self.pending.remove(p)
                z['reserved']+=1
                d.target_survivor=p['id']
                d.path=path
                d.status='en_route'
                self.jobs[d.id]=(p,z)
                return

    def step_drone(self,d):
        if d.id not in self.jobs:
            self.dispatch(d)
        if d.id not in self.jobs:
            return
        p,z=self.jobs[d.id]
        goal=z['pos'] if d.carrying else p['pos']
        here=(d.x,d.y)
        route=self.swarm._path(here,goal)
        if route!=d.path:
            self.swarm._counters['replans']+=1
        d.path=route
        if not route and here!=goal:
            if not d.carrying:
                z['reserved']-=1
                self.pending.append(p)
                del self.jobs[d.id]
                self.swarm._set_idle(d)
            return
        for _ in range(min(3,len(d.path))):
            d.x,d.y=d.path.pop(0)
        if (d.x,d.y)!=goal:
            return
        if not d.carrying:
            d.carrying=1
            d.status='returning'
            d.path=self.swarm._path(goal,z['pos'])
            return
        z['used']+=1
        z['origins'][p['origin']]=z['origins'].get(p['origin'],0)+1
        next(g for g in self.plan['groups'] if g['name']==p['origin'])['served']+=1
        del self.jobs[d.id]
        d.carrying=0
        self.swarm._set_idle(d)

    def relocate(self,policy):
        self.collapse(policy)
        frames=[]
        self.plan['displaced']=self.plan['groups'][0]['n']
        for _ in range(120):
            waiting=self.pending+self.excess+[p for d in self.world.drones if d.id in self.jobs and not d.carrying for p in [self.jobs[d.id][0]]]
            for p in waiting:
                if self.world.zone(*p['pos']).risk=='collapsing':
                    p['pos']=self.swarm._nearest_open_cell(p['pos']) or p['pos']
            count=sum(z['used'] for z in self.plan['zones'])
            frames.append(self.snapshot([p['pos'] for p in waiting],count))
            if count==self.plan['planned'] or len(frames)==120:
                break
            self.tick+=1
            self.set_risk()
            for d in self.world.drones:
                self.step_drone(d)
        self.plan.update(saved=count,unmet=self.plan['total']-count,replans=frames[-1]['replans'])
        return dict(plan=self.plan,frames=frames)
