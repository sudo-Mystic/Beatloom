"""Run the private Beatloom AI Lab on 127.0.0.1 only."""
import argparse, json, mimetypes, secrets, threading, traceback, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import lab_core as core
import manifest_editor

HERE=Path(__file__).resolve().parent
ROOT=HERE
TOKEN=secrets.token_urlsafe(32)
LOCK=threading.Lock(); JOB={'running':False,'name':'','logs':[],'error':None,'result':None}

def launch(name,func):
    with LOCK:
        if JOB['running']: raise ValueError('A job is already running')
        JOB.update(running=True,name=name,logs=[],error=None,result=None)
    def log(s):
        with LOCK: JOB['logs']=(JOB['logs']+[str(s)])[-120:]
    def run():
        try:
            result=func(log)
            with LOCK: JOB['result']=result
        except Exception as exc:
            traceback.print_exc()
            with LOCK: JOB['error']=str(exc)
        finally:
            with LOCK: JOB['running']=False
    threading.Thread(target=run,daemon=True).start()

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,content,status=200,kind='application/json'):
        if kind=='application/json': content=json.dumps(content,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.end_headers();self.wfile.write(content)
    def allowed(self): return self.headers.get('Host')==f'127.0.0.1:{self.server.server_port}'
    def do_GET(self):
        if not self.allowed(): return self.reply({'error':'Use the local URL shown in the terminal'},403)
        path=urlparse(self.path).path
        try:
            if path=='/': return self.reply((HERE/'index.html').read_text(encoding='utf-8').replace('__TOKEN__',TOKEN).encode(),kind='text/html; charset=utf-8')
            if path=='/api/status':
                with LOCK: job=dict(JOB)
                hp=ROOT/'outputs'/'critic-v0'/'history.json'
                try: history=json.loads(hp.read_text()) if hp.exists() else []
                except (ValueError,OSError): history=[]
                dataset_mode=None
                try:
                    meta=json.loads((ROOT/'dataset.json').read_text(encoding='utf-8'))
                    dataset_mode='sync' if meta.get('renderer')=='standalone-preview-sync-v1' else 'original'
                except (ValueError,OSError,AttributeError): pass
                return self.reply({'dataset_mode':dataset_mode,'stats':core.stats(ROOT),'job':job,'history':history,'manifest':(ROOT/'music_manifest.csv').exists(),'checkpoint':(ROOT/'outputs'/'critic-v0'/'last.pt').exists(),'workspace':str(ROOT)})
            if path=='/api/next': return self.reply(core.next_comparison(ROOT))
            if path.startswith('/audio/'):
                cid=path.split('/')[-1]
                with core.database(ROOT) as c: row=c.execute('SELECT path FROM candidates WHERE id=?',(cid,)).fetchone()
                if not row: return self.reply({'error':'Unknown clip'},404)
                f=(ROOT/row['path']).resolve()
                if not f.is_relative_to((ROOT/'clips').resolve()): return self.reply({'error':'Invalid path'},403)
                # Audio clips are short; serve full bytes (Chrome/Edge support PCM WAV).
                return self.reply(f.read_bytes(),kind='audio/wav')
            self.reply({'error':'Not found'},404)
        except Exception as e: self.reply({'error':str(e)},400)
    def do_POST(self):
        if not self.allowed() or self.headers.get('X-Lab-Token')!=TOKEN: return self.reply({'error':'Forbidden'},403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<=size<=65536: raise ValueError('Invalid request size')
            data=json.loads(self.rfile.read(size) or b'{}');path=urlparse(self.path).path
            if not isinstance(data,dict): raise ValueError('Expected a JSON object')
            if path=='/api/scan': return self.reply({'tracks':core.scan(ROOT,data['folder'])})
            if path=='/api/manifest-page':
                return self.reply(manifest_editor.page(ROOT,data.get('page',0),data.get('incomplete_only') is True))
            if path=='/api/save-metadata':
                with LOCK:
                    if JOB['running']: raise manifest_editor.Conflict('Wait for the current job to finish.')
                    n=manifest_editor.save(ROOT,data.get('revision'),data.get('edits'))
                return self.reply({'saved':n})
            if path=='/api/check-manifest':
                if not (ROOT/'music_manifest.csv').is_file():
                    raise ValueError('No music_manifest.csv found in this workspace. Scan music first, or use a prepared workspace.')
                tracks=core.load_tracks(ROOT)
                splits=core.assign_splits(tracks)
                return self.reply({'tracks':len(tracks),'artists':len({t['artist'] for t in tracks}),'splits':{k:len(v) for k,v in splits.items()},'beat_annotated':sum(t['bpm'] is not None for t in tracks)})
            if path=='/api/check-sync':
                launch('Check beat coverage',lambda log:core.inspect_sync(ROOT,log=log))
                return self.reply({'started':True})
            if path=='/api/generate':
                n=int(data['pairs']);
                if not 3<=n<=1000: raise ValueError('Choose 3–1000 pairs')
                sync=data.get('sync',False)
                if type(sync) is not bool: raise ValueError('Sync must be true or false')
                launch('Generate transitions',lambda log:core.generate(ROOT,n,log=log,sync=sync));return self.reply({'started':True})
            if path=='/api/rate':
                core.rate(ROOT,data['id'],data['first'],data['preference'],data.get('reasons',''));return self.reply({'saved':True})
            if path=='/api/export': return self.reply({'path':str(core.export_labels(ROOT))})
            if path=='/api/train':
                n=int(data['epochs']);
                if not 1<=n<=200: raise ValueError('Choose 1–200 epochs')
                def run(log):
                    from learn import train
                    return train(ROOT,n,bool(data.get('resume')),bool(data.get('cpu')),bool(data.get('final_test')),log)
                launch('Train critic',run);return self.reply({'started':True})
            return self.reply({'error':'Unknown operation'},404)
        except manifest_editor.Conflict as e: self.reply({'error':str(e)},409)
        except Exception as e: self.reply({'error':str(e)},400)

def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=HERE);p.add_argument('--port',type=int,default=8765);p.add_argument('--no-browser',action='store_true');args=p.parse_args()
    ROOT=args.workspace.resolve();ROOT.mkdir(parents=True,exist_ok=True);core.connect(ROOT).close()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);url=f'http://127.0.0.1:{server.server_port}'
    print(f'Beatloom AI Lab: {url}\nWorkspace: {ROOT}\nCtrl+C to stop.',flush=True)
    if not args.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__=='__main__':main()
