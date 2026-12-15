"""Local smoke test. Simulates USB and Ollama. No hardware required."""
import io,json,threading,tempfile
from unittest.mock import Mock,patch
from pathlib import Path
import numpy as np
import recognition as rec
import studio as s
def run():
    rng=np.random.default_rng(590)
    if rec.bank is None:
        assert rec.classify(None,'A',[])==('letter','A')
        rec.bank=rng.normal(size=(362,48,6))
        rec.coef=np.zeros((362,26))
    x=rng.normal(size=(48,6))
    templates=np.array([x+rng.normal(scale=.1,size=x.shape) for _ in range(12)])
    with tempfile.TemporaryDirectory() as tmp,patch.object(rec,'base',Path(tmp)):
        np.save(Path(tmp)/'submit.npy',templates)
        assert rec.discover().shape==(12,48,6)
    with patch.object(s,'port',Mock()),patch.object(s,'gestures',templates):
        def frame(a,protected=False):
            frames=[]
            lines=['GO','HOLD','STOP','TRACE '+' '.join(map(str,a.flat)),'FINAL=V distance_net=U dtw=U student_us=72300 score_us=23400']
            s.port.readline.side_effect=[(l+'\n').encode() for l in lines]
            s.capture(dict(protected=protected),frames.append)
            assert frames[0]['phase']=='GO'
            return frames[-1]
        first=frame(rec.bank[0])
        assert first['letter']=='V' and first['models']==dict(dtw='U',distance='U',joint='V')
        assert frame(rec.bank[0],True)['models'] is None
        assert frame(x)['models'] is None
        assert frame(rec.bank[0],True)['kind']=='retry'
        yes=frame(x)
        assert yes['kind']=='submit' and yes['letter']==''
        s.redeem(yes)
        try:s.redeem(yes)
        except ValueError:pass
        else:raise AssertionError('Repeat')
        result=[]
        with patch.object(s.http,'urlopen',side_effect=[io.BytesIO(b'{"response":"LLM","done":true}'),io.BytesIO(b'{"response":"A large language model","done":true}')]):
            s.generate(dict(text='LLM'),result.append)
            assert result[0]['token']=='A large language model'
    srv=s.ThreadingHTTPServer(('127.0.0.1',0),s.Handler)
    s.host='127.0.0.1:'+str(srv.server_port)
    url='http://'+s.host
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    try:
        assert s.key in s.http.urlopen(url).read().decode()
        req=s.http.Request(url+'/init',b'{}',{'Origin':url,'X-Studio':s.key})
        assert 'total' in json.load(s.http.urlopen(req))
    finally:srv.shutdown();srv.server_close()
    print('PASS - simulated recognition, gesture, one-time submission, response and local server')
if __name__=='__main__':run()
