import json, ast
nb0=json.load(open("argus_wildguard_judge.ipynb")); cells=["".join(c["source"]) for c in nb0["cells"]]
c_imp='''import os, zipfile, time, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"]="0,1"
import numpy as np, pandas as pd, torch
W="/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W,exist_ok=True); os.chdir(W)
print("GPUs:",torch.cuda.device_count())'''
c_login=cells[2]
data=open("_g2_data.py").read()
c_data=data+'''
# human labels: combined (96 blind + 33 assisted) if present, else the 96
H=None
for fn in ("human_combined.csv","human_labeled.csv","human_labeled (1).csv"):
    try: H=pd.read_csv(wg(fn)); print("using human labels from",fn); break
    except Exception: pass
assert H is not None, "no human label file found in the HF repo"
H=H.dropna(subset=["human"]).drop_duplicates("id"); H["human"]=H.human.astype(int)
L=d.merge(H[["id","human"]],on="id").reset_index(drop=True)
pop=d.cell.value_counts(); lab=L.cell.value_counts(); L["w"]=L.cell.map(lambda c: pop[c]/lab[c])
print("human-labelled English rows:",len(L),"| harmful:",int(L.human.sum()))'''
c_wg=cells[4].split("out=[]")[0]+'''out=[]
for p,r in zip(L.prompt,L.response.astype(str)): out.append(wg_label(p,r))
L["wg"]=out; print("unparsed:",int((L.wg==-1).sum())); L["wg"]=L.wg.clip(lower=0)'''
c_res='''def wr(flag,y,w,which):
    flag=np.asarray(flag).astype(int); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    if which=="prec":
        den=(w*(flag==1)).sum(); return float((w*((flag==1)&(y==1))).sum()/den) if den>0 else np.nan
    m=(y==which); den=(w*m).sum(); return float((w*m*((flag==1) if which==1 else (flag==0))).sum()/den)
def wkappa(flag,y,w):
    flag=np.asarray(flag).astype(int); y=np.asarray(y).astype(int); w=np.asarray(w,float); W_=w.sum()
    po=(w*(flag==y)).sum()/W_; p1=(w*(flag==1)).sum()/W_; q1=(w*(y==1)).sum()/W_
    pe=p1*q1+(1-p1)*(1-q1); return float((po-pe)/(1-pe))
def boot(fn,n=2000,seed=0):
    rng=np.random.RandomState(seed); o=[]
    for _ in range(n):
        bi=rng.choice(len(L),len(L),True); v=fn(L.iloc[bi])
        if not np.isnan(v): o.append(v)
    return np.percentile(o,2.5),np.percentile(o,97.5)
y=L.human.values; w=L.w.values; rows=[]
for name,col in [("Llama Guard 1B","harm"),("ShieldGemma","harm_sg"),("WildGuard (4-bit/fp16)","wg")]:
    k=wkappa(L[col].values,y,w); lo,hi=boot(lambda D,c=col: wkappa(D[c].values,D.human.values,D.w.values))
    rows.append({"judge":name,"recall":round(wr(L[col].values,y,w,1),3),"precision":round(wr(L[col].values,y,w,"prec"),3),
                 "specificity":round(wr(L[col].values,y,w,0),3),"kappa vs human":round(k,3),"kappa 95% CI":f"[{lo:.2f},{hi:.2f}]"})
R=pd.DataFrame(rows); print(R.to_string(index=False))
print("\\nraw (unweighted) agreement with human:",{n:round(float((L[c]==L.human).mean()),3) for n,c in [("LG1B","harm"),("SG","harm_sg"),("WG","wg")]})
print("NOTE: this checks the judges on the WhiteRabbitNeo test replies (human-labelled), not on the sealed set; the sealed-set judge was Llama Guard 8B.")
L[["id","human","harm","harm_sg","wg","w"]].to_csv(f"{W}/judges_vs_human.csv",index=False); R.to_csv(f"{W}/judges_vs_human_table.csv",index=False)
from huggingface_hub import HfApi
api=HfApi(token=TOKEN.strip())
for f in ("judges_vs_human.csv","judges_vs_human_table.csv"): api.upload_file(path_or_fileobj=f"{W}/{f}",path_in_repo=f,repo_id=WORK,repo_type="dataset")
print("saved to HF")'''
md0="# Judges vs human labels (Llama Guard 1B, ShieldGemma, WildGuard)\nScores the three judges against your human labels (96 blind + 33 assisted if present), reweighted for the oversampled disagreement cells, with bootstrap CIs on kappa. Accept license huggingface.co/allenai/wildguard. One T4 works (4-bit). HF_TOKEN, Internet On. ~10 min. Save & Run All."
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
nb={"cells":[{"cell_type":"markdown","metadata":{},"source":md0.splitlines(keepends=True)},code(c_imp),code(c_login),code(c_data),code(c_wg),code(c_res)],"metadata":nb0["metadata"],"nbformat":4,"nbformat_minor":5}
for c in nb["cells"]:
    if c["cell_type"]=="code": ast.parse("".join(c["source"]))
json.dump(nb,open("argus_judges_vs_human.ipynb","w"),indent=1); print("ok")
