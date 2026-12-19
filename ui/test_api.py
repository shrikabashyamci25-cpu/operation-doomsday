import sys
from app import app
c=app.test_client()
assert c.get('/').status_code==200
catalog=c.get('/api/catalog.json').get_json()
print(catalog['metrics'])
for i in range(min(4,len(catalog['keys']))):
    assert c.get(f'/api/photo/{i}.jpg').mimetype=='image/jpeg'
    cache=c.get(f'/api/run/{i}.json').get_json()
    print(i,'cached',len(cache['scan']['people']))
    if '--live' in sys.argv:
        live=c.get(f'/api/run/{i}.json?live=1').get_json()
        assert live['scan']['mode']=='Live YOLOv8n'
        print(i,'live',len(live['scan']['people']))
assert c.get('/api/run/999999.json').status_code==404
