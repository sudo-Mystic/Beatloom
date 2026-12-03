"""Small pairwise model; checkpoint/resume, baseline and held-out metrics."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from feature_base import load, FEATURE_VERSION
from lab_core import export_labels

def model_for(dim):
    return nn.Sequential(nn.Linear(dim,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def train(root, epochs=30, resume=False, cpu=False, final_test=False, log=print):
    csv=export_labels(root); raw=load(csv)
    fingerprint=hashlib.sha256(csv.read_bytes())
    for split in ('train','val','test'):
        for a,b,y in raw[split]: fingerprint.update(a.tobytes()+b.tobytes()+str(y).encode())
    fingerprint=fingerprint.hexdigest(); out=root/'outputs'/'critic-v0';out.mkdir(parents=True,exist_ok=True)
    latest=out/'last.pt'
    if latest.exists() and not resume: raise ValueError('Checkpoint already exists. Resume it or rename outputs/critic-v0 before a fresh experiment.')
    if resume and not latest.exists(): raise ValueError('No checkpoint to resume')
    torch.manual_seed(42);dev=torch.device('cuda' if torch.cuda.is_available() and not cpu else 'cpu')
    torch.set_num_threads(2)
    tr=np.concatenate([np.stack([e[i] for e in raw['train']]) for i in (0,1)],axis=0)
    mean=tr.mean(0);std=np.maximum(tr.std(0),1e-5)
    data={s:tuple(torch.as_tensor((np.stack([e[i] for e in items])-mean)/std if i<2 else [e[i] for e in items],dtype=torch.float32,device=dev) for i in range(3)) for s,items in raw.items()}
    log(f'Device: {dev}; train/val/test comparisons: '+str({s:len(d[2]) for s,d in data.items()}))
    m=model_for(len(mean)).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);loss=nn.BCEWithLogitsLoss()
    best=float('inf');best_epoch=0;history=[];start=1;best_state=None
    if resume:
        ck=torch.load(latest,map_location='cpu',weights_only=True)
        if ck['dataset_hash']!=fingerprint: raise ValueError('Ratings or features changed. Start a fresh run with new output directory.')
        m.load_state_dict(ck['state_dict']);opt.load_state_dict(ck['optimizer']);best=ck['best'];best_epoch=ck['best_epoch'];best_state=ck['best_state'];history=ck['history'];start=ck['epoch']+1
    @torch.no_grad()
    def evaluate(s):
        m.eval();a,b,y=data[s];z=(m(a)-m(b)).flatten();mask=y!=.5
        return {'loss':float(loss(z,y)), 'accuracy_non_ties':float(((z[mask]>0)==(y[mask]>.5)).float().mean()) if mask.any() else None,'comparisons':len(y),'non_ties':int(mask.sum())}
    a,b,y=data['train']
    if len(y)<10: log('WARNING: fewer than 10 training ratings. This is a plumbing test, not evidence of quality.')
    for ep in range(start,start+epochs):
        torch.manual_seed(42+ep);m.train()
        for ids in torch.randperm(len(y),device=dev).split(32):
            opt.zero_grad(set_to_none=True);z=(m(a[ids])-m(b[ids])).flatten();v=loss(z,y[ids]);v.backward();opt.step()
        val=evaluate('val');train_metrics=evaluate('train')
        history.append({'epoch':ep,'train':train_metrics,'val':val})
        if val['loss']<best:
            best=val['loss'];best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            atomic_save(dict(state_dict=best_state,mean=torch.from_numpy(mean),std=torch.from_numpy(std),input_dim=len(mean),feature_version=FEATURE_VERSION,dataset_hash=fingerprint),out/'critic.pt')
        atomic_save(dict(state_dict=m.state_dict(),optimizer=opt.state_dict(),dataset_hash=fingerprint,epoch=ep,best=best,best_epoch=best_epoch,best_state=best_state,history=history),latest)
        (out/'history.json').write_text(json.dumps(history),encoding='utf-8');log(f'Epoch {ep}: train loss {train_metrics["loss"]:.4f}; val loss {val["loss"]:.4f}; val accuracy {val["accuracy_non_ties"]}')
    m.load_state_dict(best_state)
    # Linear pairwise comparison baseline; mirrored examples avoid order bias. Ties excluded.
    x=(a-b).detach().cpu().numpy();yy=y.cpu().numpy();mask=yy!=.5
    baseline={}
    if mask.any():
        xx=x[mask]; labels=yy[mask].astype(int);reg=LogisticRegression(fit_intercept=False,max_iter=500).fit(np.concatenate([xx,-xx]),np.concatenate([labels,1-labels]))
        for s in (['val','test'] if final_test else ['val']):
            aa,bb,tt=data[s];mm=tt.cpu().numpy()!=.5
            baseline[s]=float((reg.predict((aa-bb).cpu().numpy()[mm])==tt.cpu().numpy()[mm]).mean()) if mm.any() else None
    report=dict(feature_version=FEATURE_VERSION,dataset_hash=fingerprint,device=str(dev),best_epoch=best_epoch,metrics={s:evaluate(s) for s in (['train','val','test'] if final_test else ['train','val'])},linear_baseline_accuracy=baseline,warning='Experimental. Small labels, same-artist splitting and validation do not establish professional mixing; generator differs from Beatloom production renderer.')
    (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');log('Saved '+str(out/'critic.pt'));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,default=Path(__file__).parent);p.add_argument('--epochs',type=int,default=30);p.add_argument('--resume',action='store_true');p.add_argument('--cpu',action='store_true');p.add_argument('--final-test',action='store_true');args=p.parse_args();print(json.dumps(train(args.workspace.resolve(),args.epochs,args.resume,args.cpu,args.final_test),indent=2))
