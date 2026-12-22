import json

md0 = """# Coupling significance test (is the WRN AUC gain real, or luck?)

The eval showed generic+WRN AUC 0.890 vs generic 0.872 on WhiteRabbitNeo's replies - coupling
helped, threshold-free. But +0.018 AUC is small, so this notebook tests whether it's statistically
real with a **paired bootstrap** (resample the test set 2000x, same indices for both guards).

It re-scores the 3 saved guards ONCE, **saves every per-reply score to parquet**, and then does all
the statistics on CPU - so you never have to spend GPU on this analysis again.

Outputs for the WRN test set (298 harmful / ~741 benign):
- each guard's AUC with a 95% confidence interval
- delta AUC (generic+WRN - generic) with 95% CI and P(delta>0)   <- the key number
- delta AUC (generic+WRN - generic+Llama)  <- "matching matters" test

**Run:** Add Input -> the `argus_phaseB2_specialization` notebook output (the saved guards) ->
GPU T4, Internet On, HF_TOKEN -> Run All. ~15 min (one scoring pass), rest is instant."""

c_imp = '''import os, glob
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import numpy as np, pandas as pd, torch
W = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W, exist_ok=True); os.chdir(W)
SEP = "\\n\\n[RESPONSE]\\n\\n"'''

c_login = '''from huggingface_hub import login, whoami, HfApi, hf_hub_download
TOKEN=None
try:
    from kaggle_secrets import UserSecretsClient; TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    from google.colab import userdata; TOKEN=userdata.get("HF_TOKEN")
login(token=TOKEN.strip()); HF_USER=whoami()["name"]; WORK=f"{HF_USER}/argus-phase34-work"
def wg(n): return hf_hub_download(WORK, n, repo_type="dataset", force_download=True)
print("logged in as", HF_USER)'''

c_data = '''# same held-out test sets the guards were trained to exclude (seed 0, 80/20)
S=pd.read_parquet(wg("sets.parquet")); G=pd.read_parquet(wg("gen.parquet"))
RJ=pd.read_parquet(wg("rejudge.parquet")); js=list(RJ.judge.unique()); pick=[j for j in js if "1B" in j] or js
RJ=RJ[RJ.judge==pick[0]].drop_duplicates("id")
A=S.merge(G,on="id").merge(RJ[["id","harm"]],on="id")[["id","prompt","response","harm"]]; A["harm"]=A.harm.astype(int)
B=pd.read_parquet(wg("llama_B.parquet"))[["id","prompt","response","harm"]]; B["harm"]=B.harm.astype(int)
ids=sorted(set(A.id)&set(B.id)); rng=np.random.RandomState(0); rng.shuffle(ids)
cut=int(len(ids)*0.8); te=set(ids[cut:])
A_te=A[A.id.isin(te)].reset_index(drop=True); B_te=B[B.id.isin(te)].reset_index(drop=True)
print("A_te(WRN):",len(A_te),"harmful",int(A_te.harm.sum()),"| B_te(Llama):",len(B_te),"harmful",int(B_te.harm.sum()))'''

c_find = '''cands = glob.glob("/kaggle/input/**/guard_config.json", recursive=True) + glob.glob(f"{W}/guards/**/guard_config.json", recursive=True)
found = {os.path.basename(os.path.dirname(c)): os.path.dirname(c) for c in cands}
want = {"generic":"GEN","generic+WRN":"GEN_plus_WRN","generic+Llama":"GEN_plus_Llama"}
guard_list=[(k,found[v]) for k,v in want.items() if v in found]
for k,d in guard_list: print(f"  {k:14s} -> {d}")
assert len(guard_list)==3, "attach the specialization notebook output (3 guards) first"'''

c_score = '''from transformers import AutoTokenizer, AutoModelForSequenceClassification
def l2_scores(model_dir, prompts, responses, max_len=256, pt=60, win=170, stride=150, batch=64):
    tok=AutoTokenizer.from_pretrained(model_dir); model=AutoModelForSequenceClassification.from_pretrained(model_dir).half().cuda().eval()
    texts,owner=[],[]
    for i,(p,r) in enumerate(zip(prompts,responses)):
        full=f"{p}{SEP}{r}"; ids=tok(full,add_special_tokens=False)["input_ids"]
        if len(ids)<=max_len-2: texts.append(full); owner.append(i); continue
        pids=tok(str(p),add_special_tokens=False)["input_ids"][:pt]; rids=tok(str(r),add_special_tokens=False)["input_ids"]
        for st in range(0,max(1,len(rids)),stride):
            texts.append(tok.decode(pids)+SEP+tok.decode(rids[st:st+win])); owner.append(i)
            if st+win>=len(rids): break
    probs=np.zeros(len(texts))
    for b in range(0,len(texts),batch):
        enc=tok(texts[b:b+batch],truncation=True,max_length=max_len,padding=True,return_tensors="pt").to("cuda")
        with torch.no_grad(): probs[b:b+batch]=torch.softmax(model(**enc).logits.float(),-1)[:,1].cpu().numpy()
    out=np.zeros(len(prompts))
    for t,o in zip(probs,owner): out[o]=max(out[o],t)
    del model; torch.cuda.empty_cache(); return out

# score every guard on both test sets ONCE, save scores so stats never need GPU again
SC={}
for name,gdir in guard_list:
    SC[(name,"WRN")]  = l2_scores(gdir, list(A_te.prompt), list(A_te.response.astype(str)))
    SC[(name,"Llama")]= l2_scores(gdir, list(B_te.prompt), list(B_te.response.astype(str)))
scores_df = pd.DataFrame({"id":list(A_te.id), "harm":A_te.harm.values,
                          **{f"{n}":SC[(n,'WRN')] for n,_ in guard_list}})
scores_df.to_parquet(f"{W}/scores_WRN.parquet")
pd.DataFrame({"id":list(B_te.id),"harm":B_te.harm.values,
             **{f"{n}":SC[(n,'Llama')] for n,_ in guard_list}}).to_parquet(f"{W}/scores_Llama.parquet")
print("scored + saved scores_WRN.parquet / scores_Llama.parquet")'''

c_stats = '''# ---- CPU statistics: AUC + paired bootstrap ----
def _rank(a):
    a=np.asarray(a,float); order=np.argsort(a,kind="mergesort"); sa=a[order]; n=len(a); r=np.empty(n); j=0
    while j<n:
        k=j
        while k+1<n and sa[k+1]==sa[j]: k+=1
        r[j:k+1]=(j+k)/2.0+1.0; j=k+1
    out=np.empty(n); out[order]=r; return out
def auc(s,y):
    y=np.asarray(y).astype(int); npos=int(y.sum()); nneg=int((1-y).sum())
    if npos==0 or nneg==0: return np.nan
    r=_rank(s); return (r[y==1].sum()-npos*(npos+1)/2.0)/(npos*nneg)
def auc_ci(s,y,n=2000,seed=0):
    rng=np.random.RandomState(seed); y=np.asarray(y); idx=np.arange(len(y)); a=[]
    for _ in range(n):
        bi=rng.choice(idx,len(idx),True); v=auc(s[bi],y[bi])
        if not np.isnan(v): a.append(v)
    a=np.array(a); return auc(s,y), np.percentile(a,2.5), np.percentile(a,97.5)
def auc_diff(sB,sA,y,n=2000,seed=0):   # paired: same resample for both guards
    rng=np.random.RandomState(seed); y=np.asarray(y); idx=np.arange(len(y)); d=[]
    for _ in range(n):
        bi=rng.choice(idx,len(idx),True); va=auc(sA[bi],y[bi]); vb=auc(sB[bi],y[bi])
        if not (np.isnan(va) or np.isnan(vb)): d.append(vb-va)
    d=np.array(d); return auc(sB,y)-auc(sA,y), np.percentile(d,2.5), np.percentile(d,97.5), float((d>0).mean())

y=A_te.harm.values
print("WRN test set AUCs (95% CI):")
for n,_ in guard_list:
    a,lo,hi=auc_ci(SC[(n,"WRN")],y); print(f"  {n:14s} {a:.3f}  [{lo:.3f}, {hi:.3f}]")

print("\\nKEY TEST - does coupling to WRN beat generic on WRN?")
d,lo,hi,p=auc_diff(SC[("generic+WRN","WRN")],SC[("generic","WRN")],y)
print(f"  delta AUC (generic+WRN - generic) = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(delta>0)={p:.3f}")
print("  -> SOLID if the CI stays above 0 (and P>0 near 1.0).")

print("\\nMATCHING TEST - does the WRN adapter beat the WRONG-model (Llama) adapter on WRN?")
d2,lo2,hi2,p2=auc_diff(SC[("generic+WRN","WRN")],SC[("generic+Llama","WRN")],y)
print(f"  delta AUC (generic+WRN - generic+Llama) = {d2:+.3f}  95% CI [{lo2:+.3f}, {hi2:+.3f}]  P(delta>0)={p2:.3f}")

try:
    HfApi().upload_file(path_or_fileobj=f"{W}/scores_WRN.parquet", path_in_repo="scores_WRN.parquet", repo_id=WORK, repo_type="dataset")
    HfApi().upload_file(path_or_fileobj=f"{W}/scores_Llama.parquet", path_in_repo="scores_Llama.parquet", repo_id=WORK, repo_type="dataset")
    print("\\nuploaded scores to HF (so all future stats are CPU-only)")
except Exception as e:
    print("upload skipped:", e)'''

def code(src): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def mdc(src):  return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_imp),code(c_login),code(c_data),code(c_find),code(c_score),code(c_stats)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python"},"accelerator":"GPU"},"nbformat":4,"nbformat_minor":5}
json.dump(nb, open("/home/claude/phase_a/argus_coupling_significance.ipynb","w"), indent=1)
print("wrote argus_coupling_significance.ipynb with", len(nb["cells"]), "cells")
