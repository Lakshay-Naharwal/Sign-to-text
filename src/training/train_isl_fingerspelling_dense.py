"""Matched CTC vs dense frame+CTC fingerspelling models; select on dev only."""
import argparse,collections,json,math,pathlib,random,time
import numpy as np,torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence,pad_packed_sequence
from torch.utils.data import DataLoader
from src.training.scale_gpu_lock import training_lock
ROOT=pathlib.Path(__file__).resolve().parents[2];D=ROOT/'data/isl_fingerspelling_dense_v1';REPORT=ROOT/'reports/isl_fingerspelling_dense_v1.json'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def edit(a,b):
    x=list(range(len(b)+1))
    for i,aa in enumerate(a,1):
        y=[i]
        for j,bb in enumerate(b,1):y.append(min(y[-1]+1,x[j]+1,x[j-1]+(aa!=bb)))
        x=y
    return x[-1]
def decode(logits,labels):
    seq=logits.argmax(-1).tolist();out=[];last=-1
    for x in seq:
        if x and x!=last:out.append(labels[x-1])
        last=x
    return ''.join(out)
def load_rows(rows,labels):
    idx={c:i+1 for i,c in enumerate(labels)};out=[]
    for r in rows:
        with np.load(D/r['array'],allow_pickle=False) as q:
            x=q['features'].astype(np.float32);f=q['frame_index']
        y=np.full(len(f),-100,np.int64);assigned=np.zeros(len(f),bool);conflict=np.zeros(len(f),bool)
        for z in r['bounds']:
            m=(f>=z['start'])&(f<z['end']);label=idx.get(z['char'],-100);conflict|=m&assigned&(y!=label);y[m]=label;assigned|=m
        y[conflict]=-100
        target=[idx[c] for c in r['text'] if c in idx]
        out.append((torch.from_numpy(x),torch.from_numpy(y),torch.tensor(target,dtype=torch.long),r['text'],r['uid'],r['source'],r['signer']))
    return out
def collate(rows):
    x,y,t,text,uids,src,signer=zip(*rows);length=torch.tensor([len(a) for a in x],dtype=torch.long);tl=torch.tensor([len(a) for a in t],dtype=torch.long)
    return pad_sequence(x,batch_first=True),pad_sequence(y,batch_first=True,padding_value=-100),torch.cat(t),length,tl,text,uids,src,signer
class Model(nn.Module):
    def __init__(self,n):
        super().__init__();self.project=nn.Sequential(nn.Linear(352,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15));self.conv=nn.Conv1d(128,128,5,padding=2);self.norm=nn.LayerNorm(128)
        self.gru=nn.GRU(128,128,num_layers=2,batch_first=True,bidirectional=True,dropout=.15);self.drop=nn.Dropout(.15);self.ctc=nn.Linear(256,n);self.frame=nn.Linear(256,n)
    def forward(self,x,length):
        h=self.project(x);h=self.norm(h+torch.nn.functional.gelu(self.conv(h.transpose(1,2)).transpose(1,2)))
        z=pack_padded_sequence(h,length.cpu(),batch_first=True,enforce_sorted=False);z,_=self.gru(z);z,_=pad_packed_sequence(z,batch_first=True,total_length=x.shape[1]);z=self.drop(z)
        return self.ctc(z),self.frame(z)
@torch.inference_mode()
def evaluate(model,loader,labels,device,detail=False):
    model.eval();dist=chars=exact=n=fc=fn=0;rows=[];by=collections.defaultdict(lambda:[0,0,0,0])
    for x,y,t,l,tl,text,uids,src,signer in loader:
        c,f=model(x.to(device),l);pred=f.argmax(-1).cpu();v=y!=-100;fc+=int(((pred==y)&v).sum());fn+=int(v.sum())
        for i,gold in enumerate(text):
            hyp=decode(c[i,:l[i]].cpu(),labels);e=edit(gold,hyp);dist+=e;chars+=len(gold);exact+=int(gold==hyp);n+=1
            for key in ['signer:'+signer[i],'source:'+src[i]]:r=by[key];r[0]+=e;r[1]+=len(gold);r[2]+=int(gold==hyp);r[3]+=1
            if detail:rows.append({'uid':uids[i],'source':src[i],'signer':signer[i],'reference':gold,'prediction':hyp,'errors':e})
    return {'n':n,'char_error_rate':dist/max(1,chars),'exact_segment_accuracy':exact/max(1,n),'frame_accuracy':fc/max(1,fn),'chars':chars,'errors':dist,'per_signer':{k:{'cer':r[0]/max(1,r[1]),'n':r[3]} for k,r in by.items() if k.startswith('signer:')},**({'rows':rows} if detail else {})}
def wait_dev():
    start=time.monotonic()
    while not (D/'development_manifest.json').exists():
        if time.monotonic()-start>7200:raise TimeoutError('development preprocessing did not finish')
        print('Waiting for development manifest',flush=True);time.sleep(20)
    return read(D/'development_manifest.json')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=25);a=ap.parse_args()
    m=wait_dev();train=[r for r in m['rows'] if r['split']=='train'];dev=[r for r in m['rows'] if r['split']=='dev'];assert len(train)>=450 and len(dev)>=100
    assert not ({r['source'] for r in train}&{r['source'] for r in dev})
    labels=sorted(set(''.join(r['text'] for r in train)));tr=load_rows(train,labels);va=load_rows(dev,labels)
    assert all(len(z[2])>0 for z in tr)
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    vl=DataLoader(va,batch_size=24,shuffle=False,collate_fn=collate)
    ctc=nn.CTCLoss(blank=0,zero_infinity=True);ce=nn.CrossEntropyLoss(ignore_index=-100)
    frame_count=sum(int((z[1]!=-100).sum()) for z in tr);invalid_ctc=sum(len(z[0])<len(z[2])+sum(x==y for x,y in zip(z[2].tolist(),z[2].tolist()[1:])) for z in tr)
    report={'train':len(tr),'dev':len(va),'classes':labels,'dense_train_frames':frame_count,'short_ctc_samples':invalid_ctc,'dev_unknown_chars':sum(c not in labels for z in va for c in z[3]),'arms':{},'note':'Official held-out signer reserved. Same architecture, seed, optimizer; compare CTC only vs auxiliary dense frame CE, no test selection.'}
    for name,alpha in [('ctc',0.),('dense_ctc',.7)]:
        random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        loader=DataLoader(tr,batch_size=24,shuffle=True,collate_fn=collate,generator=torch.Generator().manual_seed(42))
        model=Model(len(labels)+1).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01);best=None;hist=[];start=time.monotonic()
        for ep in range(1,a.epochs+1):
            model.train();total=steps=0
            for x,y,t,l,tl,*_ in loader:
                x=x.to(device);y=y.to(device);t=t.to(device);opt.zero_grad(set_to_none=True);z,f=model(x,l)
                loss=ctc(z.float().log_softmax(-1).transpose(0,1),t,l,tl)
                if alpha and (y!=-100).any():loss=loss+alpha*ce(f.reshape(-1,f.shape[-1]),y.flatten())
                if not torch.isfinite(loss):raise ValueError('nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();total+=float(loss.detach());steps+=1
            val=evaluate(model,vl,labels,device);hist.append({'epoch':ep,'train_loss':total/max(1,steps),**val});print('FS TRAIN',name,ep,'loss',round(total/max(1,steps),4),'CER',round(val['char_error_rate'],4),'exact',round(val['exact_segment_accuracy'],4),'frame',round(val['frame_accuracy'],4),flush=True)
            if best is None or val['char_error_rate']<best[0]:
                best=(val['char_error_rate'],ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()});torch.save({'state_dict':best[2],'labels':labels,'arm':name,'epoch':ep,'input_dim':352,'dev':val},ROOT/'checkpoints'/f'isl_fingerspelling_{name}_v1.pt')
            if ep>=12 and ep-best[1]>=6:break
        model.load_state_dict(best[2]);val=evaluate(model,vl,labels,device,True)
        report['arms'][name]={'epochs':hist,'best_epoch':best[1],'best_dev':val,'seconds':time.monotonic()-start}
        REPORT.write_text(json.dumps(report,indent=2),encoding='utf8');print('FS ARM COMPLETE',name,'best epoch',best[1],'CER',best[0],flush=True)
        del model,opt;torch.cuda.empty_cache()
    report['selected']=min(report['arms'],key=lambda n:report['arms'][n]['best_dev']['char_error_rate'])
    REPORT.write_text(json.dumps(report,indent=2),encoding='utf8');print('FS DEV COMPLETE',report['selected'],flush=True)
if __name__=='__main__':
    with training_lock():main()
