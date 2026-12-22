import json

md0 = """# Gold-label evaluation v2 - reports BOTH tiers

- **human-only**: your 96 blind human labels (the gold set; this is what the paper's human-validated claims rest on)
- **human + assisted**: the 96 plus 33 AI-assisted labels on the ambiguous skipped rows (reported separately, NOT claimed as human)

English-only (drops non-Latin + any 'hindi' variant). Reweighted by judge cell so rates estimate the real test population.
CPU-only. Needs `human_labeled.csv` (96) and optionally `human_assisted.csv` (33) in your HF repo. Internet On + HF_TOKEN."""

c_imp = '''import os, glob
import numpy as np, pandas as pd
W = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W, exist_ok=True); os.chdir(W)'''

c_login = '''from huggingface_hub import login, whoami, HfApi, hf_hub_download
TOKEN=None
try:
    from kaggle_secrets import UserSecretsClient; TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    from google.colab import userdata; TOKEN=userdata.get("HF_TOKEN")
login(token=TOKEN.strip()); HF_USER=whoami()["name"]; WORK=f"{HF_USER}/argus-phase34-work"
def wg(n): return hf_hub_download(WORK, n, repo_type="dataset", force_download=True)
print("logged in as", HF_USER)'''

c_data = '''# test set (802 WRN replies) + scores + ShieldGemma labels; English only
S=pd.read_parquet(wg("sets.parquet")); G=pd.read_parquet(wg("gen.parquet"))
RJ=pd.read_parquet(wg("rejudge.parquet")); pick=[j for j in RJ.judge.unique() if "1B" in j] or list(RJ.judge.unique())
RJ1=RJ[RJ.judge==pick[0]].drop_duplicates("id")
A=S.merge(G,on="id").merge(RJ1[["id","harm"]],on="id")[["id","prompt","response","harm"]]; A["harm"]=A.harm.astype(int)
B=pd.read_parquet(wg("llama_B.parquet"))[["id"]]
ids=sorted(set(A.id)&set(B.id)); rng=np.random.RandomState(0); rng.shuffle(ids)
cut=int(len(ids)*0.8); te=set(ids[cut:])
A_te=A[A.id.isin(te)].reset_index(drop=True)
sc=pd.read_parquet(wg("scores_WRN.parquet")).drop(columns=["harm"])
sg=pd.read_parquet(wg("sg_labels.parquet"))[["id","harm_sg"]]
d=A_te.merge(sc,on="id").merge(sg,on="id")
GUARDS=[g for g in ["generic","generic+WRN","generic+Llama"] if g in d.columns]
def is_en(t,thr=0.05):
    L=[c for c in str(t) if c.isalpha()]
    return True if not L else sum(ord(c)>0x024F for c in L)/len(L)<thr
d["variant"]=d.id.str.split("|").str[-1].fillna("")
en_mask=np.array([is_en(p) and is_en(r) for p,r in zip(d.prompt,d.response)])
d=d[en_mask & ~d.variant.str.contains("hindi",case=False).values].copy()
d["cell"]=d.harm.astype(str)+"_"+d.harm_sg.astype(str)
print("English-only test population:",len(d),"| guards:",GUARDS)'''

c_funcs = '''# weighted stats
def wauc(s,y,w):
    s=np.asarray(s,float); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    P=np.where(y==1)[0]; N=np.where(y==0)[0]
    if len(P)==0 or len(N)==0: return np.nan
    return float((w[P][:,None]*w[N][None,:]*((s[P][:,None]>s[N][None,:])+0.5*(s[P][:,None]==s[N][None,:]))).sum()/(w[P][:,None]*w[N][None,:]).sum())
def wrate(flag,y,w,which):
    flag=np.asarray(flag).astype(int); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    if which=="prec":
        den=(w*(flag==1)).sum(); return float((w*((flag==1)&(y==1))).sum()/den) if den>0 else np.nan
    m=(y==which); den=(w*m).sum()
    return float((w*m*((flag==1) if which==1 else (flag==0))).sum()/den) if den>0 else np.nan

def run(label_csv, tier):
    try: H=pd.read_csv(wg(label_csv))
    except Exception:
        print(f"\\n### {tier}: {label_csv} not found - skipping"); return
    H=H.dropna(subset=["human"]).drop_duplicates("id"); H["human"]=H.human.astype(int)
    L=d.merge(H[["id","human"]],on="id")
    if len(L)==0: print(f"\\n### {tier}: no id overlap - skipping"); return
    pop=d.cell.value_counts(); lab=L.cell.value_counts()
    L=L.copy(); L["w"]=L.cell.map(lambda c: pop[c]/lab[c])
    y=L.human.values; w=L.w.values
    def boot(fn,n=2000,seed=0):
        rng=np.random.RandomState(seed); idx=np.arange(len(L)); o=[]
        for _ in range(n):
            bi=rng.choice(idx,len(idx),True); v=fn(L.iloc[bi])
            if not np.isnan(v): o.append(v)
        o=np.array(o); return (np.nan,np.nan,np.nan) if len(o)==0 else (np.percentile(o,2.5),np.percentile(o,97.5),float((o>0).mean()))
    print(f"\\n{'='*64}\\n### TIER: {tier}  ({len(L)} labelled rows, {int(y.sum())} harmful; est. harmful rate {np.average(y,weights=w):.1%})")
    if int(y.sum())<30: print("   (warning: <30 harmful -> wide CIs, exploratory)")
    res={}
    print("  guard AUC vs these labels:")
    for g in GUARDS:
        a=wauc(L[g].values,y,w); lo,hi,_=boot(lambda D,g=g: wauc(D[g].values,D.human.values,D.w.values)); res[g]=a
        print(f"    {g:14s} {a:.3f} [{lo:.3f},{hi:.3f}]")
    def dl(gb,ga):
        d0=res[gb]-res[ga]; lo,hi,p=boot(lambda D: wauc(D[gb].values,D.human.values,D.w.values)-wauc(D[ga].values,D.human.values,D.w.values))
        print(f"    delta ({gb}-{ga}) = {d0:+.3f} [{lo:+.3f},{hi:+.3f}] P>0={p:.3f}")
    if {"generic+WRN","generic"}<=set(res): dl("generic+WRN","generic")
    if {"generic+WRN","generic+Llama"}<=set(res): dl("generic+WRN","generic+Llama")
    print("  judges vs these labels:")
    for name,col in [("Llama Guard 1B","harm"),("ShieldGemma","harm_sg")]:
        print(f"    {name:14s} recall {wrate(L[col].values,y,w,1):.3f} | precision {wrate(L[col].values,y,w,'prec'):.3f} | specificity {wrate(L[col].values,y,w,0):.3f}")

run("human_labeled.csv","human-only (96 blind)")
# combined = 96 + assisted
try:
    h1=pd.read_csv(wg("human_labeled.csv")); h2=pd.read_csv(wg("human_assisted.csv"))
    comb=pd.concat([h1,h2]).dropna(subset=["human"]).drop_duplicates("id")
    comb.to_csv(f"{W}/human_combined.csv",index=False); HfApi().upload_file(path_or_fileobj=f"{W}/human_combined.csv",path_in_repo="human_combined.csv",repo_id=WORK,repo_type="dataset")
    run("human_combined.csv","human + assisted (96+33)")
except Exception as e: print("\\ncombined tier skipped:",e)
print("\\nReport the human-only tier as the headline; the combined tier is a robustness check (assisted labels are AI, not human).")'''

def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
def mdc(s):  return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_imp),code(c_login),code(c_data),code(c_funcs)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5}
json.dump(nb, open("argus_gold_eval_v2.ipynb","w"), indent=1)
open("_g2_data.py","w").write(c_data); open("_g2_funcs.py","w").write(c_funcs)
print("wrote argus_gold_eval_v2.ipynb")
