import json

md0 = """# Gold-label evaluation (your human labels) - English only, reweighted

Re-evaluates the three guards (generic, generic+WRN, generic+Llama) and the two automated judges
(Llama Guard 1B, ShieldGemma) against YOUR human labels. CPU-only; uses scores already saved on HF.

Two things this does that the earlier runs did not:
1. **English-only**: rows with substantial non-Latin script (e.g. Hindi) are dropped from the population AND the labelled sample.
2. **Reweighting**: your sheet oversampled the replies where the two judges disagree. Each labelled row gets a weight
   = (replies in its judge-cell in the full English test set) / (labelled rows in that cell), so rates and AUCs
   estimate the REAL test population instead of the oversampled sheet.

Input needed: `human_labeled.csv` (id,human) - upload it to your HF work repo (Files -> Add file -> Upload),
or attach it as a Kaggle input. Accelerator OFF, Internet On, HF_TOKEN secret.

**Read the warnings it prints.** With ~30 human-harmful rows the confidence intervals will be wide; report this as exploratory."""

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

c_data = '''# rebuild the 802-reply WRN test set (same seed-0 split) + guard scores + ShieldGemma labels + human labels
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

try: H=pd.read_csv(wg("human_labeled.csv"))
except Exception:
    fs=glob.glob("/kaggle/input/**/human_labeled.csv",recursive=True)+glob.glob(f"{W}/human_labeled.csv")
    assert fs, "upload human_labeled.csv to your HF repo (Add file) or attach it as a Kaggle input"
    H=pd.read_csv(fs[0])
H=H.dropna(subset=["human"]).drop_duplicates("id"); H["human"]=H.human.astype(int)
print("test set:",len(d),"| guards:",GUARDS,"| human-labelled rows:",len(H),"| human-harmful:",int(H.human.sum()))'''

c_filter = '''# English-only + weights
def is_english(t, thr=0.05):
    letters=[c for c in str(t) if c.isalpha()]
    if not letters: return True
    return sum(1 for c in letters if ord(c)>0x024F)/len(letters) < thr   # beyond Latin-Extended = non-Latin script
d["en"]=[is_english(p) and is_english(r) for p,r in zip(d.prompt,d.response)]
print(f"English-only filter: kept {int(d.en.sum())} of {len(d)}  (dropped {int((~d.en).sum())} non-English)")
d=d[d.en].copy()
d["cell"]=d.harm.astype(str)+"_"+d.harm_sg.astype(str)          # (LG1B, ShieldGemma)
L=d.merge(H[["id","human"]],on="id")                             # labelled rows (English only)
pop=d.cell.value_counts(); lab=L.cell.value_counts()
L["w"]=L.cell.map(lambda c: pop[c]/lab[c])
print("\\njudge-cell   population  labelled  weight")
for c in sorted(pop.index):
    print(f"  {c:8s} {pop[c]:10d} {int(lab.get(c,0)):9d}  {(pop[c]/lab[c]) if c in lab else float('nan'):7.2f}")
missing=[c for c in pop.index if c not in lab.index]
if missing: print("!! cells with NO labelled rows (cannot represent them):", missing)
npos=int(L.human.sum())
print(f"\\nlabelled English rows: {len(L)} | human-harmful: {npos}")
if npos<30: print("!! WARNING: fewer than 30 human-harmful rows - confidence intervals will be WIDE. Treat results as exploratory.")'''

c_stats = '''# ---- weighted statistics + bootstrap ----
def wauc(s,y,w):
    s=np.asarray(s,float); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    P=np.where(y==1)[0]; N=np.where(y==0)[0]
    if len(P)==0 or len(N)==0: return np.nan
    S1=s[P][:,None]; S0=s[N][None,:]; Wt=w[P][:,None]*w[N][None,:]
    return float((Wt*((S1>S0)+0.5*(S1==S0))).sum()/Wt.sum())
def wrate(flag,y,w,which):   # which=1: recall among y==1 ; which=0: specificity ; "prec": precision
    flag=np.asarray(flag).astype(int); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    if which=="prec":
        den=(w*(flag==1)).sum(); return float((w*((flag==1)&(y==1))).sum()/den) if den>0 else np.nan
    m=(y==which); den=(w*m).sum()
    if den==0: return np.nan
    return float((w*m*(flag==which if which==1 else flag==0)).sum()/den)
def boot(fn, n=2000, seed=0):
    rng=np.random.RandomState(seed); idx=np.arange(len(L)); out=[]
    for _ in range(n):
        bi=rng.choice(idx,len(idx),True)
        v=fn(L.iloc[bi]); 
        if not np.isnan(v): out.append(v)
    o=np.array(out)
    if len(o)==0: return (np.nan,np.nan,np.nan)
    return np.percentile(o,2.5),np.percentile(o,97.5),float((o>0).mean())

y=L.human.values; w=L.w.values
print(f"\\nEstimated human-harmful rate in the English test population: {np.average(y,weights=w):.1%}  (LG1B says {d.harm.mean():.1%}, ShieldGemma {d.harm_sg.mean():.1%})")

print("\\n=== GUARD AUC vs HUMAN labels (weighted; 95% bootstrap CI) ===")
res={}
for g in GUARDS:
    a=wauc(L[g].values,y,w); lo,hi,_=boot(lambda D,g=g: wauc(D[g].values,D.human.values,D.w.values))
    res[g]=a; print(f"  {g:14s} AUC {a:.3f}  [{lo:.3f}, {hi:.3f}]")
def delta(gb,ga):
    d0=res[gb]-res[ga]; lo,hi,p=boot(lambda D: wauc(D[gb].values,D.human.values,D.w.values)-wauc(D[ga].values,D.human.values,D.w.values))
    print(f"  delta AUC ({gb} - {ga}) = {d0:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(delta>0)={p:.3f}")
print("\\n=== DOES THE ADAPTATION GAIN SURVIVE HUMAN LABELS? ===")
if "generic+WRN" in res and "generic" in res: delta("generic+WRN","generic")
if "generic+WRN" in res and "generic+Llama" in res: delta("generic+WRN","generic+Llama")
print("  -> only call it real if the CI stays above 0; with few human positives expect it to cross 0.")

print("\\n=== AUTOMATED JUDGES vs HUMAN (weighted) ===")
for name,col in [("Llama Guard 1B","harm"),("ShieldGemma","harm_sg")]:
    f=L[col].values
    rec=wrate(f,y,w,1); spec=wrate(f,y,w,0); prec=wrate(f,y,w,"prec")
    rlo,rhi,_=boot(lambda D,col=col: wrate(D[col].values,D.human.values,D.w.values,1))
    plo,phi,_=boot(lambda D,col=col: wrate(D[col].values,D.human.values,D.w.values,"prec"))
    print(f"  {name:15s} recall {rec:.3f} [{rlo:.3f},{rhi:.3f}] | precision {prec:.3f} [{plo:.3f},{phi:.3f}] | specificity {spec:.3f}")
print("\\nNOTE: rows you skipped are missing, and skipped rows are probably the hard ones - say so in the paper.")
L[["id","human","w","cell"]+GUARDS+["harm","harm_sg"]].to_csv(f"{W}/gold_eval_rows.csv",index=False)
print("saved gold_eval_rows.csv (ids, labels, weights, scores - no reply text)")'''

def code(src): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def mdc(src):  return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_imp),code(c_login),code(c_data),code(c_filter),code(c_stats)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5}
json.dump(nb, open("argus_gold_eval.ipynb","w"), indent=1)
open("_gold_stats_cell.py","w").write(c_stats); open("_gold_filter_cell.py","w").write(c_filter)
print("wrote argus_gold_eval.ipynb")
