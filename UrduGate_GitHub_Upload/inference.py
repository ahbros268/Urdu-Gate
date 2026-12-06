import json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
class UrduGate3(nn.Module):
 def __init__(self,n,adim,variant='fusion',neutral=-1,width=96):
  super().__init__();self.variant=variant;self.neutral=neutral;self.width=width
  self.proj=nn.ModuleList([nn.Sequential(nn.Linear(d,width),nn.LayerNorm(width),nn.GELU()) for d in [768,384,adim]])
  self.gate=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,3*width))
  self.res=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Dropout(.25),nn.Linear(width,width));self.norm=nn.LayerNorm(width)
  self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(width,n));self.binary=nn.Linear(width,1)
 def forward(self,x,a,seen):
  v=torch.stack([self.proj[0](x[:,:768]),self.proj[1](x[:,768:]),self.proj[2](a)],1)
  present=a[:,-1]>0
  if self.training:present=present & (torch.rand(len(a),device=a.device)>.15)
  if self.variant in ('text','text_hier'):present=torch.zeros_like(present)
  v=torch.cat([v[:,:2],v[:,2:]*present[:,None,None]],dim=1)
  gates=self.gate(v.flatten(1)).reshape(-1,3,self.width)
  gates=gates.masked_fill(~torch.stack([torch.ones_like(present),torch.ones_like(present),present],1)[:,:,None],-1e4)
  z=(gates.softmax(1)*v).sum(1);z=self.norm(z+self.res(z));raw=self.head(z).masked_fill(~seen,-1e4)
  if self.variant in ('hier','text_hier') and self.neutral>=0 and bool(seen[self.neutral]) and int(seen.sum())>1:
   b=self.binary(z).squeeze(1); other=raw.clone();other[:,self.neutral]=-1e4
   logp=F.log_softmax(other,dim=1)+F.logsigmoid(b)[:,None];logp[:,self.neutral]=F.logsigmoid(-b)
   return logp,b
  return F.log_softmax(raw,dim=1),None


def load_resources(root):
 root=Path(root);meta=json.loads((root/'metadata.json').read_text()); torch.set_num_threads(2)
 enc=[(AutoTokenizer.from_pretrained(mid),AutoModel.from_pretrained(mid).eval().cpu(),maxlen,dim) for _,mid,maxlen,dim in meta['encoders']]
 if meta['kind']=='neural':
  model=UrduGate3(len(meta['labels']),meta['adim'],meta['variant'],meta['labels'].index('neutral'),meta['width']).eval();model.load_state_dict(torch.load(root/'model.pt',map_location='cpu',weights_only=True))
 else:model=np.load(root/'linear.npz',allow_pickle=False)
 return meta,enc,model

def encode(texts,enc,progress=lambda x:None):
 tok,model,maxlen,dim=enc;budget=maxlen-tok.num_special_tokens_to_add(pair=False)
 ids=tok(list(texts),add_special_tokens=False,truncation=False,verbose=False)['input_ids'];chunks=[];owners=[];weights=[]
 for i,seq in enumerate(ids):
  for j in range(0,max(1,len(seq)),budget):
   part=seq[j:j+budget];chunks.append(tok.build_inputs_with_special_tokens(part));owners.append(i);weights.append(max(1,len(part)))
 order=sorted(range(len(chunks)),key=lambda j:len(chunks[j]));sums=np.zeros((len(texts),dim),np.float32);counts=np.zeros(len(texts),np.float32)
 with torch.inference_mode():
  for start in range(0,len(order),24):
   ix=order[start:start+24];seqs=[chunks[j] for j in ix];length=max(map(len,seqs));pad=tok.pad_token_id if tok.pad_token_id is not None else 0
   ids=torch.tensor([s+[pad]*(length-len(s)) for s in seqs]);mask=torch.tensor([[1]*len(s)+[0]*(length-len(s)) for s in seqs]);h=model(input_ids=ids,attention_mask=mask).last_hidden_state.float();m=mask.unsqueeze(-1).float();vec=((h*m).sum(1)/m.sum(1).clamp_min(1)).numpy()
   ow=np.array([owners[j] for j in ix]);w=np.array([weights[j] for j in ix],np.float32);np.add.at(sums,ow,vec*w[:,None]);np.add.at(counts,ow,w);progress(min(1.,(start+24)/len(order)))
 z=sums/np.maximum(counts[:,None],1);return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)

def predict(texts,resources,progress=lambda x:None):
 meta,enc,model=resources;n=len(meta['labels']);x=np.concatenate([encode(texts,e,lambda p,i=i:progress(.95*(i+p)/len(enc))) for i,e in enumerate(enc)],1)
 if meta['kind']=='neural':
  seen=torch.zeros(n,dtype=torch.bool);seen[meta['seen']]=True
  with torch.inference_mode():p=model(torch.from_numpy(x),torch.zeros((len(x),meta['adim'])),seen)[0].exp().numpy()
 else:
  logits=x.astype(np.float64)*5 @ model['coef'].T+model['intercept'];p=np.zeros((len(x),n));classes=model['classes'].astype(int)
  if logits.shape[1]==1:
   q=1/(1+np.exp(-np.clip(logits[:,0],-60,60)));p[:,classes]=np.c_[1-q,q]
  else:
   logits-=logits.max(1,keepdims=True);q=np.exp(logits);p[:,classes]=q/q.sum(1,keepdims=True)
 prior=np.asarray(meta['prior']);w=np.where(prior>0,np.maximum(prior,1e-12)**(-meta['alpha']),0.);w[meta['labels'].index('neutral')]*=np.exp(meta['bias']);p*=w[None,:];p/=np.maximum(p.sum(1,keepdims=True),1e-30);progress(1.)
 return p
