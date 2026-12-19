from engine import *
def check():
    for key in FRAMES[:4]:
        s=Mission(detect(key))
        before=s.approach()
        for i in range(3):
            outcome=copy.deepcopy(s).relocate(i)
            p=outcome['plan']
            print(key,i,p['saved'],p['planned'],len(outcome['frames']),p['replans'])
            assert p['total']==len(s.scan['people'])+16
            assert p['saved']+p['unmet']==p['total']
            assert p['saved']==sum(z['used'] for z in p['zones'])==sum(g['served'] for g in p['groups'])
            assert p['displaced']==before[-1]['safe']+16
            assert p['planned']+p['shield']<=36
            assert all(g['quota']>=1 and g['served']<=g['quota']<=g['n'] for g in p['groups'])
            for z in p['zones']:
                assert z['used']<=z['reserved']<=z['slots']<=min(z['stock'])
            for frame in before+outcome['frames']:
                for d in frame['drones']:
                    assert all(frame['risk'][j]!='2' for j in d['path']), (frame['tick'],d)
            for f in outcome['frames']:
                assert f['risk'][159]=='2'
                assert f['safe']+sum(f['waiting'].values())+sum(d['cargo'] for d in f['drones'])==p['total']
if __name__=='__main__':
    check()
