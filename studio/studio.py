import csv,json,os,secrets,threading,time,webbrowser,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import urllib.request as http
from recognition import bank,np,base,discover,classify
try:
    import serial
    from serial.tools.list_ports import comports
except ImportError:
    serial=None
key=secrets.token_hex(20)
model=os.getenv('SYEN_MODEL','qwen2.5:3b')
lock=threading.Lock()
port=None
gestures=discover() if bank is not None else np.empty((0,48,6))
print('Using Joint only.' if bank is None else 'Loaded 362 letters.',len(gestures),'infinity strokes.',flush=True)
def connect(name):
    global port
    if port:port.close()
    port=None
    if not serial:raise ValueError('Install pyserial in your SYEN environment.')
    ports=list(comports())
    if not ports:raise ValueError("No USB serial ports found. Reconnect the pen and select Rescan.")
    if not name:
        devices=[p.device for p in ports if p.vid==0x16c0 or 'TEENSY' in str(p.description).upper()]
        if len(devices)!=1:raise ValueError('Select your Teensy port in Settings.')
        name=devices[0]
    if name not in [p.device for p in ports]:raise ValueError('Port unavailable. Reconnect USB.')
    with_serial=serial.Serial(name,115200,timeout=.12,write_timeout=1)
    try:
        for _ in range(8):
            with_serial.write(b'?')
            until=time.monotonic()+.45
            while time.monotonic()<until:
                msg=with_serial.readline().decode(errors='ignore').strip()
                if msg.startswith('ERR'):raise ValueError(msg)
                if msg.startswith('SYFEAT1 ') and msg.endswith(' READY'):
                    if 'fa980606c916e012 feature312 ASK1 ' not in msg:raise ValueError('Upload the SYEN Ask sketch for stroke data.')
                    port=with_serial
                    return
        raise ValueError('No READY signal. Check the IMU and Ask firmware.')
    except Exception:
        with_serial.close()
        raise
pending=None
def redeem(d):
    global pending
    with lock:
        if not pending or pending[1]<time.monotonic() or pending[0]!=d.get('ticket'):
            raise ValueError('Record a fresh infinity gesture first.')
        pending=None
def capture(d,emit):
    global pending
    pending=None
    if not port:raise ValueError('Connect the pen in Settings.')
    port.reset_input_buffer()
    port.write(b'F')
    end=time.monotonic()+7
    x=None
    while time.monotonic()<end:
        line=port.readline().decode(errors='replace').strip()
        if line in ['GO','HOLD','STOP','MOVING']:emit(dict(phase=line))
        if line.startswith(('RETRY','ERR')):raise ValueError(line)
        if line.startswith('TRACE '):
            x=np.asarray(line.split()[1:],float).reshape(48,6)
            if not np.isfinite(x).all():raise ValueError('Invalid trace')
        if line.startswith('FINAL='):
            if x is None:raise ValueError('Missing trace. Check Ask firmware.')
            f=dict(t.split('=',1) for t in line.split() if '=' in t)
            start=time.perf_counter()
            kind,letter=classify(x,f['FINAL'],gestures,d.get('protected',False))
            if kind=='submit':pending=(secrets.token_hex(20),time.monotonic()+90)
            ms=(int(f['student_us'])+int(f['score_us']))/1000
            models = dict(dtw=f.get('dtw'), distance=f.get('distance_net'), joint=f['FINAL']) if kind=='letter' else None
            emit(dict(kind=kind,letter=letter,models=models,ticket=pending[0] if pending else None,trace=x.tolist(),board=round(ms,1),host=round((time.perf_counter()-start)*1000,1)))
            return
    raise ValueError('Capture timed out. Reconnect in Settings.')
def generate(d,emit):
    text=d['text'].strip()[:3000]
    if not text:raise ValueError('Write a question first.')
    def normalize(v):
        return ''.join(c for c in v.casefold() if c.isalnum())
    for instructions in (
        "Answer questions or explain terms briefly. Infer obvious typos. Never just repeat the input.",
        "Give a useful one-sentence explanation of the likely meaning. If unclear, ask a specific question."
    ):
        data=dict(model=model,prompt=text,system=instructions,stream=True)
        req=http.Request('http://127.0.0.1:11434/api/generate',json.dumps(data).encode(),{'Content-Type':'application/json'})
        buf=''
        started=False
        with http.urlopen(req,timeout=65) as r:
            for line in r:
                obj=json.loads(line)
                if obj.get('error'):raise ValueError(obj['error'])
                buf+=obj.get('response','')
                if started or len(normalize(buf))>len(normalize(text)):
                    if buf:emit(dict(token=buf))
                    started=True
                    buf=''
                if obj.get('done'):break
            else:raise ValueError('Ollama stopped responding.')
        if started:return
        if normalize(buf) and normalize(buf)!=normalize(text):
            emit(dict(token=buf))
            return
    emit(dict(token="SYEN could not get an explanation from Qwen. Check the letters and try a longer question."))
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path!='/' or self.headers.get('Host')!=host:return self.send_error(404)
        data=(base/'index.html').read_text(encoding='utf8').replace('SESSION_KEY',key).encode()
        self.send_response(200)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        global port,gestures
        if self.headers.get('Host')!=host or self.headers.get('X-Studio')!=key or self.headers.get('Origin')!='http://'+host:return self.send_error(403)
        self.send_response(200)
        self.send_header('Content-Type','application/x-ndjson')
        self.end_headers()
        def emit(o):
            self.wfile.write((json.dumps(o)+'\n').encode())
            self.wfile.flush()
        try:
            d=json.loads(self.rfile.read(min(16000,int(self.headers['content-length']))))
            if self.path=='/ask':
                redeem(d)
                return generate(d,emit)
            if self.path=='/model':
                with http.urlopen('http://127.0.0.1:11434/api/tags',timeout=3) as r:
                    return emit(dict(online=model in [m['name'] for m in json.load(r)['models']]))
            with lock:
                if self.path=='/rescan':gestures=discover() if bank is not None else np.empty((0,48,6))
                elif self.path=='/connect':
                    connect(d.get('name'))
                    print('Connected on',port.port,flush=True)
                elif self.path=='/capture':
                    try:return capture(d,emit)
                    except OSError:
                        if port:port.close()
                        port=None
                        raise
                emit(dict(port=port.port if port else '',ports=[p.device for p in comports()] if serial else [],total=len(gestures),model=model))
        except Exception as e:
            print(self.path,str(e),flush=True)
            emit(dict(error=str(e)))
if __name__=='__main__':
    if os.name=='nt' and '--test' not in sys.argv:
        import subprocess,shutil
        try:
            with http.urlopen('http://127.0.0.1:11434/api/tags',timeout=2):pass
        except OSError:
            exe=shutil.which('ollama')
            if exe:
                env=os.environ.copy()
                if Path(r'D:\OllamaModels').is_dir():env['OLLAMA_MODELS']=r'D:\OllamaModels'
                env['OLLAMA_HOST']='127.0.0.1:11434'
                subprocess.Popen([exe,'serve'],env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    host='127.0.0.1:'+str(server.server_port)
    print('SYEN Studio   http://'+host+'   Keep this window open. Ctrl+C to quit.',flush=True)
    if '--test' not in sys.argv:webbrowser.open('http://'+host)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if port:port.close()
        server.server_close()
