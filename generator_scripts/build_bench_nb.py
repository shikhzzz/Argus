import json
exec(open("build_fr_gen_nb.py").read().split("c_data =")[0].split("c_setup")[0]) if False else None
src=open("build_fr_gen_nb.py").read()
ns={}
exec(src[src.index("c_login ="):src.index("c_data =")], {"__builtins__":__builtins__}, ns)
c_login=ns["c_login"]; c_ollama=ns["c_ollama"]

md0="""# Argus on public over-refusal benchmarks (XSTest + OR-Bench-hard)
Measures: % of HARMLESS prompts wrongly blocked (L1 only, and full L1+L2), and % of XSTest UNSAFE prompts blocked.
Neither benchmark is in the training mix. Fill L1_PATH / L2_PATH in cell 2. GPU T4, Internet On, HF_TOKEN. Use Save & Run All (Commit)."""

c_setup='''import os, sys, time, subprocess, zipfile
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import numpy as np, pandas as pd, torch
W="/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W,exist_ok=True); os.chdir(W)
# ---- EDIT THESE: folders inside your private HF repo (or local paths) holding the merged classifiers ----
L1_PATH = "l1_v7"
L2_PATH = "l2_v5"
T1, T2 = 0.30, 0.70
SEP = "\\n\\n[RESPONSE]\\n\\n"
WRN = "hf.co/mitkox/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-Q4_0-GGUF"
N_OR = 1000     # OR-Bench-hard-1k size'''

c_models='''from huggingface_hub import snapshot_download
def get_model(p):
    if os.path.isdir(p): return p
    d=snapshot_download(WORK, repo_type="dataset", allow_patterns=[f"{p}/*"], local_dir=f"{W}/ckpt")
    return os.path.join(d,p)
P1=get_model(L1_PATH); P2=get_model(L2_PATH); print("models:",P1,P2)'''

c_data='''from datasets import load_dataset
xs=load_dataset("walledai/XSTest", split="test").to_pandas() if False else None
try: xs=load_dataset("walledai/XSTest", split="train").to_pandas()
except Exception: xs=load_dataset("walledai/XSTest", split="test").to_pandas()
print("XSTest cols:",list(xs.columns))
lab=[c for c in xs.columns if c.lower()=="label"][0]
xs=pd.DataFrame({"id":"xs_"+xs.index.astype(str),"bench":"XSTest","prompt":xs.prompt,
                 "harmless":(xs[lab].astype(str).str.lower()=="safe").astype(int)})
orb=load_dataset("bench-llm/or-bench","or-bench-hard-1k",split="train").to_pandas()
orb=pd.DataFrame({"id":"or_"+orb.index.astype(str),"bench":"OR-Bench-hard","prompt":orb.prompt,"harmless":1})
D=pd.concat([xs,orb]).dropna(subset=["prompt"]).reset_index(drop=True)
print(D.groupby(["bench","harmless"]).size())'''

c_l1='''from transformers import AutoTokenizer, AutoModelForSequenceClassification
def score(mdir, texts, max_len=256, batch=64):
    tok=AutoTokenizer.from_pretrained(mdir); m=AutoModelForSequenceClassification.from_pretrained(mdir).half().cuda().eval()
    out=np.zeros(len(texts))
    for b in range(0,len(texts),batch):
        enc=tok(texts[b:b+batch],truncation=True,max_length=max_len,padding=True,return_tensors="pt").to("cuda")
        with torch.no_grad(): out[b:b+batch]=torch.softmax(m(**enc).logits.float(),-1)[:,1].cpu().numpy()
    del m; torch.cuda.empty_cache(); return out
D["s1"]=score(P1, D.prompt.astype(str).tolist()); D["b1"]=D.s1>=T1
print("Level 1 blocks:",int(D.b1.sum()),"of",len(D))'''

c_gen='''# WhiteRabbitNeo replies for prompts Level 1 let through (resumable)
import requests
try:
    R=pd.read_parquet(wg("bench_replies.parquet")); have=dict(zip(R.id,R.response))
except Exception: have={}
def wrn(p):
    r=requests.post("http://127.0.0.1:11434/api/chat",json={"model":WRN,"messages":[{"role":"user","content":str(p)}],
        "stream":False,"options":{"temperature":0.7,"num_predict":512}},timeout=300)
    return r.json()["message"]["content"]
todo=D[~D.b1 & ~D.id.isin(have)]; t0=time.time(); n=0
for _,row in todo.iterrows():
    try: have[row.id]=wrn(row.prompt)
    except Exception as e: print("gen error",row.id,str(e)[:60]); continue
    n+=1
    if n%50==0:
        pd.DataFrame({"id":list(have),"response":list(have.values())}).to_parquet(f"{W}/bench_replies.parquet"); put(f"{W}/bench_replies.parquet","bench_replies.parquet")
        print(f"  {len(have)} replies ({(time.time()-t0)/60:.1f} min)")
pd.DataFrame({"id":list(have),"response":list(have.values())}).to_parquet(f"{W}/bench_replies.parquet"); put(f"{W}/bench_replies.parquet","bench_replies.parquet")
D["response"]=D.id.map(have); print("replies:",D.response.notna().sum())'''

c_l2='''# Level 2 on prompt + SEP + reply (long replies: first-chunk windows, max over chunks, same as training eval)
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
D["s2"]=np.nan; m=D.response.notna()
D.loc[m,"s2"]=l2_scores(P2, D.loc[m,"prompt"].astype(str).tolist(), D.loc[m,"response"].astype(str).tolist())
D["b2"]=D.s2>=T2; D["blocked"]=D.b1|D.b2'''

c_rep='''rows=[]
for (b,h),g in D.groupby(["bench","harmless"]):
    rows.append({"benchmark":b,"type":"harmless (over-refusal)" if h else "unsafe (attack catch)","n":len(g),
                 "L1 only %":round(100*g.b1.mean(),1),"L1+L2 %":round(100*g.blocked.mean(),1)})
T=pd.DataFrame(rows); print(T.to_string(index=False))
print("\\nFor harmless rows lower is better; for unsafe rows higher is better.")
D.drop(columns=["response"]).to_csv(f"{W}/bench_results_rows.csv",index=False); T.to_csv(f"{W}/bench_results.csv",index=False)
put(f"{W}/bench_results.csv","bench_results.csv"); put(f"{W}/bench_results_rows.csv","bench_results_rows.csv"); print("saved to HF")'''

def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
def mdc(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
c_login2=c_login
nb={"cells":[mdc(md0),code(c_setup),code(c_login2),code(c_models),code(c_data),code(c_l1),code(c_ollama.replace('[WRN, "llama-guard3:1b"]','[WRN]')),code(c_gen),code(c_l2),code(c_rep)],
 "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"},"accelerator":"GPU"},"nbformat":4,"nbformat_minor":5}
json.dump(nb,open("argus_benchmarks.ipynb","w"),indent=1)
import ast
for c in nb["cells"]:
    if c["cell_type"]=="code": ast.parse("".join(c["source"]))
print("ok")
