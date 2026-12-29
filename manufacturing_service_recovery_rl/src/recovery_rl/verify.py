"""Verify a downloaded release without retraining or re-evaluating a policy."""
import base64,csv,gzip,hashlib,json
import numpy as np
from . import read,sha,OUT
from .scenarios import scenario

def verify():
    for m in read('manifests/models.json'):
        assert sha(m['path'])==m['sha256'],m['path']
    for path,h in read('manifests/lock.json')['files'].items():assert sha(path)==h
    html=(OUT/'replay/index.html').read_text(encoding='utf8')
    encoded=html.split("atob('")[1].split("')")[0]
    db=json.loads(gzip.decompress(base64.b64decode(encoded)))
    with (OUT/'manifests/events.csv').open() as f:
        records={(int(r['root']),int(r['index']),r['method']):r for r in csv.DictReader(f)}
    assert len(db['items'])==600 and len(records)==5400
    counted=0
    for item in db['items']:
        tr=scenario(item['root'],item['i'])
        assert tr.digest==item['h'] and np.array_equal(tr.down,item['d'])
        assert np.array_equal(np.rint(tr.z*1000).astype(int),item['z'])
        for name,data in item['m'].items():
            row=records.pop((tr.root,tr.index,name))
            a=np.array(data,dtype='<i2')
            assert a.shape==(300,15) and row['hash']==tr.digest
            assert hashlib.sha256(a.tobytes()).hexdigest()==row['event_sha256']
            s=a[:,:8]
            failures=np.where(tr.down.repeat(2,1),np.choose(s,[5,5,5,1,0]),0)
            assert np.array_equal(failures@np.tile([3,1],4),a[:,12])
            assert np.array_equal(2*(s!=0).sum(1),a[:,13])
            assert np.array_equal((a[:,10]>=0).astype(int)+((a[:,9]>0)&(a[:,9]<=8)),a[:,14])
            assert int(row['loss'])==a[:,12:].sum()
            counted+=1
    assert not records
    print('Verified models, locks, 600 common traces and',counted,'episode logs')
if __name__=='__main__':verify()
