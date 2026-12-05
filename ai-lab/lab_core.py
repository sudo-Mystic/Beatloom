"""Local, experimental data generation and preference collection. No external uploads."""
from pathlib import Path
from contextlib import closing, contextmanager
import csv, hashlib, itertools, json, math, random, sqlite3, subprocess, os, shutil
import numpy as np
import soundfile as sf
from scipy import signal

RATE=24000
DURATION=20
CENTER=10
FORMATS={'.wav','.flac','.mp3','.ogg','.aiff','.aif'}
FIELDS=['path','family','artist','rights','bpm','anchor_seconds']

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def connect(root):
    c=sqlite3.connect(root/'lab.sqlite3',timeout=30)
    c.row_factory=sqlite3.Row
    c.executescript('''CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, split TEXT NOT NULL, pair_id TEXT NOT NULL, technique TEXT NOT NULL, path TEXT NOT NULL, metadata TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS comparisons(id TEXT PRIMARY KEY, split TEXT NOT NULL, pair_id TEXT NOT NULL, a TEXT NOT NULL REFERENCES candidates(id), b TEXT NOT NULL REFERENCES candidates(id));
    CREATE TABLE IF NOT EXISTS ratings(id TEXT PRIMARY KEY REFERENCES comparisons(id), preference TEXT NOT NULL, reasons TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    ''')
    return c

@contextmanager
def database(root):
    """Commit or roll back first, then release the SQLite file handle."""
    with closing(connect(root)) as c, c:
        yield c


def scan(root, folder):
    folder=Path(folder).expanduser().resolve()
    if not folder.is_dir(): raise ValueError('Music folder does not exist')
    dest=root/'music_manifest.csv'
    if dest.exists(): raise ValueError('music_manifest.csv already exists; edit it or rename it before rescanning')
    files=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in FORMATS)
    if not files: raise ValueError('No supported audio found')
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,FIELDS);w.writeheader()
        for p in files: w.writerow(dict(path=str(p),family=p.stem,artist='',rights='',bpm='',anchor_seconds=''))
    return len(files)

def load_tracks(root):
    manifest=root/'music_manifest.csv'
    with manifest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    tracks=[]; seen=set()
    for i,r in enumerate(rows,2):
        if not all(r.get(k,'').strip() for k in ('path','family','artist','rights')): raise ValueError(f'Manifest line {i}: fill path, family, artist and rights (record the actual license/permission)')
        p=(root/r['path']).resolve()
        if not p.is_file() or p.suffix.lower() not in FORMATS: raise ValueError(f'Unsupported or missing audio on line {i}: {p}')
        h=digest(p)
        if h in seen: raise ValueError(f'Duplicate recording on line {i}; remove duplicates')
        seen.add(h)
        bpm=float(r['bpm']) if r.get('bpm','').strip() else None
        anchor=float(r['anchor_seconds']) if r.get('anchor_seconds','').strip() else None
        if (bpm is None)!=(anchor is None): raise ValueError(f'Line {i}: provide both BPM and beat anchor or neither')
        if bpm is not None and (not 60<=bpm<=200 or not math.isfinite(anchor) or anchor<0): raise ValueError(f'Invalid beat data on line {i}')
        tracks.append(dict(path=p,hash=h,family=r['family'].strip().casefold(),artist=r['artist'].strip().casefold(),rights=r['rights'].strip(),bpm=bpm,anchor=anchor))
    return tracks

def assign_splits(tracks, seed=42):
    # Connected components of artist and remix family, then assign entire groups.
    parents=list(range(len(tracks)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    owners={}
    for i,t in enumerate(tracks):
        for k in ('artist','family'):
            key=(k,t[k]); j=owners.setdefault(key,i); parents[find(i)]=find(j)
    groups={}
    for i,t in enumerate(tracks): groups.setdefault(find(i),[]).append(t)
    gs=list(groups.values()); random.Random(seed).shuffle(gs)
    if len(gs)<6: raise ValueError('Need at least six independent artist/family groups (two per split); preferably many more')
    n=max(2,round(len(gs)*.15)); out={'train':gs[2*n:],'val':gs[:n],'test':gs[n:2*n]}
    return {k:[t for g in v for t in g] for k,v in out.items()}

def read_excerpt(t, cue, ratio):
    # Decode only required window; local soundfile, optional ffmpeg atempo for time-stretch.
    info=sf.info(t['path']); sr=info.samplerate
    start=round((cue-CENTER*ratio)*sr); count=round(DURATION*ratio*sr)
    if start<0 or start+count>info.frames: raise ValueError('Insufficient cue context')
    with sf.SoundFile(t['path']) as f:
        f.seek(start); x=f.read(count,dtype='float32',always_2d=True)
    if x.shape[1]==1: x=np.repeat(x,2,axis=1)
    elif x.shape[1]!=2: raise ValueError('Only mono/stereo source supported')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite audio')
    g=math.gcd(sr,RATE); x=signal.resample_poly(x,RATE//g,sr//g,axis=0).astype('<f4')
    if abs(ratio-1)>1e-5:
        ffmpeg=os.environ.get('BEATLOOM_FFMPEG','ffmpeg')
        try:
            # Stretch the two halves separately so the annotated beat lands at the common center.
            parts=[]
            for part in np.array_split(x,2):
                data=subprocess.run([ffmpeg,'-nostdin','-v','error','-f','f32le','-ar',str(RATE),'-ac','2','-i','pipe:0','-af',f'atempo={ratio:.9f}','-f','f32le','pipe:1'],input=part.astype('<f4').tobytes(),capture_output=True,check=True,timeout=90).stdout
                y=np.frombuffer(data,dtype='<f4').reshape(-1,2)
                if abs(len(y)-CENTER*RATE)>RATE*.15: raise ValueError('Unexpected stretch length')
                parts.append(signal.resample(y,CENTER*RATE,axis=0).astype('float32'))
            x=np.concatenate(parts)
        except FileNotFoundError as e: raise ValueError('FFmpeg is required for unequal annotated BPMs') from e
    if len(x)!=DURATION*RATE: x=signal.resample(x,DURATION*RATE,axis=0).astype('float32')
    rms=float(np.sqrt(np.mean(x*x)))
    if rms<.005: raise ValueError('Quiet source excerpt')
    # Fixed pre-gain, only attenuation; match variants separately below.
    return x*min(1,.12/rms)

def pair_cues(a,b):
    annotated=a['bpm'] is not None and b['bpm'] is not None
    bpm=(a['bpm']+b['bpm'])/2 if annotated else None
    ratios=[bpm/t['bpm'] if annotated else 1. for t in (a,b)]
    if any(not .85<=r<=1.18 for r in ratios): raise ValueError('Tempo mismatch too large for pilot')
    cues=[]
    for t,r in zip((a,b),ratios):
        inf=sf.info(t['path']); dur=inf.frames/inf.samplerate
        target=dur*.5
        if annotated:
            beat=60/t['bpm']; target=t['anchor']+round((target-t['anchor'])/beat)*beat
        if target<CENTER*r or target+CENTER*r>dur: raise ValueError('Source too short for 20-second context')
        cues.append(target)
    return cues,ratios,bpm

def variants(a,b,bpm):
    # All candidates use identical source excerpts and overall duration.
    n=len(a); t=np.arange(n)/RATE-CENTER
    low=signal.butter(2,160,fs=RATE,output='sos')
    la=signal.sosfilt(low,a,axis=0); lb=signal.sosfilt(low,b,axis=0)
    result={}
    for name,width,bass in [('short_blend',2,False),('long_blend',8,False),('bass_exchange',8,True),('medium_blend',4,False)]:
        if bpm: width=max(2,round(width*bpm/60/2)*2)*60/bpm
        u=np.clip(t/width+.5,0,1); ga=np.cos(u*np.pi/2)[:,None]; gb=np.sin(u*np.pi/2)[:,None]
        if bass:
            swap=np.clip(t/.15+.5,0,1)[:,None]; x=(a-la)*ga+(b-lb)*gb+la*ga*(1-swap)+lb*gb*swap
        else: x=a*ga+b*gb
        edge=np.minimum(np.arange(n)/(RATE*.025),np.arange(n)[::-1]/(RATE*.025)).clip(0,1)[:,None]
        result[name]=(x*edge).astype('float32')
    # Equal RMS across full excerpts, attenuation only, common peak ceiling; not LUFS.
    target=min(.12,*[float(np.sqrt(np.mean(x*x))) for x in result.values()])
    result={k:x*target/max(1e-8,float(np.sqrt(np.mean(x*x)))) for k,x in result.items()}
    peak=max(float(np.max(np.abs(x))) for x in result.values()); factor=min(1.,.95/max(peak,1e-8))
    return {k:x*factor for k,x in result.items()}

def collect_sync_grids(split, log):
    from beat_grid import estimate
    candidates={}
    rejected={}
    for name, items in split.items():
        candidates[name]=ready=[]
        rejected[name]=missing=[]
        for track in items:
            if track['bpm'] is not None:
                ready.append({**track,'grid_source':'manual'})
                continue
            try:
                grid=estimate(track['path'])
                ready.append({**track,'bpm':grid.bpm,'anchor':grid.anchor,'grid_source':'estimated'})
                log(f"{track['path'].name}: estimated {grid.bpm:.2f} BPM")
            except (ValueError,RuntimeError,OSError) as exc:
                missing.append((track['path'].name,str(exc)))
                log(f"Skip {track['path'].name}: {exc}")
    return candidates,rejected


def find_sync_pair(items, has_ffmpeg, log, *, max_decode=24):
    """Find one audible, usable pair without writing any dataset files."""
    ordered=sorted(items,key=lambda track:track['bpm'])
    tried=0
    stretch_needed=False
    # Search adjacent BPM neighbors across the split before widening the gap.
    # One bad file must not consume every trial by being paired with the whole crate.
    for gap in range(1,len(ordered)):
        compatible_tempo=False
        for i in range(len(ordered)-gap):
            a,b=ordered[i],ordered[i+gap]
            if (a['bpm']+b['bpm'])/(2*a['bpm'])>1.18:
                continue
            compatible_tempo=True
            try:
                cues,ratios,bpm=pair_cues(a,b)
            except (ValueError,RuntimeError,OSError):
                continue
            if not has_ffmpeg and any(abs(r-1)>1e-5 for r in ratios):
                stretch_needed=True
                continue
            if tried>=max_decode:
                return None,'Beat coverage is inconclusive: the preview check reached its decode limit. Try a smaller crate or remove unusable tracks.'
            tried+=1
            try:
                for track,cue,ratio in zip((a,b),cues,ratios):
                    read_excerpt(track,cue,ratio)
            except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
                log(f"Preview check skipped {a['path'].name} / {b['path'].name}: {exc}")
                continue
            return (a,b),None
        if not compatible_tempo:
            break
    if stretch_needed:
        return None,'Install FFmpeg for unequal BPMs, or use tracks at the same tempo.'
    return None,'No usable pair. Check clip length, steady cues, audio level and similar BPMs.'


def sync_plan(split, log):
    candidates,rejected=collect_sync_grids(split,log)
    has_ffmpeg=shutil.which(os.environ.get('BEATLOOM_FFMPEG','ffmpeg')) is not None
    first={}
    report={}
    for name,items in candidates.items():
        grid_count=len(items)
        if grid_count<2:
            pair=None
            note='Not enough reliable beat grids; add music or verify BPM and beat anchors.'
        else:
            pair,note=find_sync_pair(items,has_ffmpeg,log)
        if pair is not None:
            first[name]=pair
        report[name]={
            'tracks':len(split[name]),
            'manual':sum(t['grid_source']=='manual' for t in items),
            'estimated':sum(t['grid_source']=='estimated' for t in items),
            'needs_grid':len(rejected[name]),
            'ready':pair is not None,
            'example_pair':[t['path'].name for t in pair] if pair else None,
            'note':note,
        }
        log(f"{name.upper()}: {'ready' if pair else note}")
    return candidates,first,report


def inspect_sync(root, log=print, seed=42):
    """Dry-run the same readiness test used when a synced dataset is created."""
    split=assign_splits(load_tracks(root),seed)
    _,first,report=sync_plan(split,log)
    return {'ready':len(first)==len(split),'splits':report}


def generate(root, max_pairs=30, seed=42, log=print, *, sync=False):
    tracks=load_tracks(root); split=assign_splits(tracks,seed)
    manifest=root/'dataset.json'
    fresh=not manifest.exists()
    candidates=split
    first={}
    if sync and fresh:
        candidates,first,report=sync_plan(split,log)
        blocked=[f"{name}: {item['note']}" for name,item in report.items() if not item['ready']]
        if blocked:
            raise ValueError(' '.join(blocked)+' No dataset was created.')
    elif sync:
        # Preserve the grid and candidate ordering of previously frozen datasets.
        candidates,_=collect_sync_grids(split,log)
    # Freeze dataset provenance; prevent later split changes or source replacement.
    provenance={'seed':seed,'tracks':{s:[{k:(str(v) if k=='path' else v) for k,v in t.items()} for t in ts] for s,ts in split.items()},'renderer':'standalone-preview-v1','rate':RATE,'seconds':DURATION}
    if sync:
        provenance['renderer']='standalone-preview-sync-v1'
        provenance['grids']={k:[{field:t[field] for field in ('hash','bpm','anchor','grid_source')} for t in ts] for k,ts in candidates.items()}
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=provenance: raise ValueError('Dataset changed. Use a new workspace or archive dataset.json, clips and lab.sqlite3 together.')
    if not manifest.exists(): manifest.write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    (root/'clips').mkdir(exist_ok=True)
    counts={}; rng=random.Random(seed)
    with database(root) as c:
        for s,ts in candidates.items():
            # Avoid materializing quadratic pair lists for large libraries.
            pool=list(itertools.combinations(ts,2)) if len(ts)<=300 else [tuple(rng.sample(ts,2)) for _ in range(max_pairs*10)]
            rng.shuffle(pool)
            if s in first:
                a,b=first[s]
                # Respect the original order for pair IDs and avoid a reverse duplicate.
                chosen=(a,b) if ts.index(a)<ts.index(b) else (b,a)
                pool=[chosen,*[p for p in pool if p!=chosen and p!=chosen[::-1]]]
            wanted=max(1,round(max_pairs*({'train':.7,'val':.15,'test':.15}[s])))
            existing={r[0] for r in c.execute('SELECT DISTINCT pair_id FROM candidates WHERE split=?',(s,))}; done=len(existing)
            for a,b in pool:
                if done>=wanted: break
                pair=hashlib.sha256((a['hash']+b['hash']).encode()).hexdigest()[:24]
                if pair in existing: continue
                try:
                    cues,ratios,bpm=pair_cues(a,b); x,y=[read_excerpt(t,cu,r) for t,cu,r in zip((a,b),cues,ratios)]
                    mixes=variants(x,y,bpm)
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:
                    log(f'Skip {a["path"].name} / {b["path"].name}: {e}'); continue
                meta=json.dumps(dict(source_hashes=[a['hash'],b['hash']],families=[a['family'],b['family']],artists=[a['artist'],b['artist']],cue_seconds=cues,ratios=ratios,annotated_bpm=bpm))
                if sync:
                    details=json.loads(meta)
                    details['grid_sources']=[a['grid_source'],b['grid_source']]
                    meta=json.dumps(details)
                ids=[]
                for technique,z in mixes.items():
                    cid=hashlib.sha256((pair+'|'+technique).encode()).hexdigest()[:32]; relative=f'clips/{cid}.wav'
                    sf.write(root/relative,z,RATE,subtype='PCM_16'); ids.append(cid)
                    c.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?)',(cid,s,pair,technique,relative,meta))
                for ca,cb in itertools.combinations(ids,2):
                    cid=hashlib.sha256((ca+'|'+cb).encode()).hexdigest()[:24]
                    c.execute('INSERT INTO comparisons VALUES(?,?,?,?,?)',(cid,s,pair,ca,cb))
                c.commit(); done+=1; existing.add(pair); log(f'{s}: {done}/{wanted} pairs')
            counts[s]=done
    if min(counts.values())==0: raise ValueError(f'No usable pairs in at least one split: {counts}. Add longer compatible tracks.')
    return counts

def stats(root):
    with database(root) as c:
        return {s:dict(total=c.execute('SELECT count(*) FROM comparisons WHERE split=?',(s,)).fetchone()[0],rated=c.execute('SELECT count(*) FROM comparisons JOIN ratings USING(id) WHERE split=?',(s,)).fetchone()[0],usable=c.execute("SELECT count(*) FROM comparisons JOIN ratings USING(id) WHERE split=? AND preference IN ('a','b','tie')",(s,)).fetchone()[0]) for s in ('train','val','test')}

def next_comparison(root):
    with database(root) as c:
        r=c.execute('SELECT comparisons.* FROM comparisons LEFT JOIN ratings USING(id) WHERE ratings.id IS NULL ORDER BY RANDOM() LIMIT 1').fetchone()
    if not r: return None
    order=[r['a'],r['b']]; random.SystemRandom().shuffle(order)
    return {'id':r['id'],'clips':order}

def rate(root,cid,first,preference,reasons=''):
    if preference not in ('a','b','tie','both_bad','skip'): raise ValueError('Invalid preference')
    with database(root) as c:
        row=c.execute('SELECT * FROM comparisons WHERE id=?',(cid,)).fetchone()
        if not row or first not in (row['a'],row['b']): raise ValueError('Invalid comparison')
        if first==row['b'] and preference in ('a','b'): preference={'a':'b','b':'a'}[preference]
        c.execute('INSERT INTO ratings(id,preference,reasons) VALUES(?,?,?)',(cid,preference,reasons[:1000]))

def export_labels(root):
    dest=root/'labels.csv'
    with database(root) as c, dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['split','track_a_family','track_b_family','clip_a','clip_b','preference'])
        for r in c.execute('SELECT x.split,x.a,x.b,r.preference,a.metadata,a.path ap,b.path bp FROM comparisons x JOIN ratings r ON x.id=r.id JOIN candidates a ON x.a=a.id JOIN candidates b ON x.b=b.id ORDER BY x.id'):
            m=json.loads(r['metadata']); w.writerow([r['split'],*m['families'],r['ap'],r['bp'],r['preference']])
    return dest
