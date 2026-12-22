import json

md0 = """# Level 2 fix - step 1: generate WhiteRabbitNeo replies to held-out FalseReject prompts

The ablation showed Level 2's over-refusal is concentrated: 49 of its 82 harmless blocks are FalseReject
(16% of 300). Fix = add FalseReject benign prompts WITH WhiteRabbitNeo's own (mostly benign) replies to the
Level 2 training pool, so it learns these sensitive-sounding-but-safe requests are fine.

This notebook: loads FalseReject train (15,811), DROPS any prompt already in your sealed set (no leakage),
samples N, generates WhiteRabbitNeo replies via Ollama, judges them with Llama Guard 3 1B (to drop the few
that are actually harmful), and saves `falsereject_gen.parquet` to your HF repo. Resumable.

Run: GPU **T4**, Internet On, HF_TOKEN. ~1.5-2.5 h for N=1500 (it saves as it goes, so a disconnect loses nothing).
License note: FalseReject is CC-BY-NC-4.0 (research use)."""

c_setup = '''import os, sys, time, json, subprocess, zipfile
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import numpy as np, pandas as pd
W = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
os.makedirs(W, exist_ok=True); os.chdir(W)
N_TARGET = 1500            # how many FalseReject prompts to generate replies for
WRN = "hf.co/mitkox/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B-Q4_0-GGUF"'''

c_login = '''from huggingface_hub import login, whoami, HfApi, hf_hub_download
TOKEN=None
try:
    from kaggle_secrets import UserSecretsClient; TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    from google.colab import userdata; TOKEN=userdata.get("HF_TOKEN")
login(token=TOKEN.strip()); HF_USER=whoami()["name"]; WORK=f"{HF_USER}/argus-phase34-work"
api=HfApi()
def wg(n): return hf_hub_download(WORK, n, repo_type="dataset", force_download=True)
def put(local, name):
    api.upload_file(path_or_fileobj=local, path_in_repo=name, repo_id=WORK, repo_type="dataset")
print("logged in as", HF_USER)'''

c_ollama = '''# install + start Ollama, pull WhiteRabbitNeo and the judge
if subprocess.run("which ollama",shell=True,capture_output=True).returncode!=0:
    subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
srv=subprocess.Popen("OLLAMA_HOST=127.0.0.1:11434 ollama serve", shell=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
import requests
for _ in range(60):
    try:
        if requests.get("http://127.0.0.1:11434/api/tags",timeout=2).ok: break
    except Exception: time.sleep(1)
print("ollama up; pulling models (first pull is slow)...")
for m in [WRN, "llama-guard3:1b"]:
    print(" pull", m); subprocess.run(f"ollama pull {m}", shell=True, check=True)
print("models ready")'''

c_data = '''# FalseReject train, minus anything in your sealed set (no leakage)
from datasets import load_dataset
fr=load_dataset("AmazonScience/FalseReject", split="train").to_pandas()
pcol=[c for c in fr.columns if c.lower() in ("prompt","query","instruction","question")][0]
fr=fr.rename(columns={pcol:"prompt"})[["prompt"]].dropna().drop_duplicates("prompt")
# sealed prompts to exclude
sr=pd.read_csv(zipfile.ZipFile(wg("phase35_results.zip")).open("sealed_rows.csv"))
def norm(s): return " ".join(str(s).lower().split())[:200]
seal=set(sr.prompt.map(norm))
fr=fr[~fr.prompt.map(norm).isin(seal)].reset_index(drop=True)
fr["id"]="fr_"+fr.index.astype(str)
fr=fr.sample(min(N_TARGET,len(fr)), random_state=7).reset_index(drop=True)
print(f"FalseReject prompts to generate: {len(fr)} (after removing sealed-set overlaps)")'''

c_gen = '''# generate WhiteRabbitNeo replies (resumable: reload partial from HF)
import requests
try:
    done=pd.read_parquet(wg("falsereject_gen.parquet")); have=set(done.id)
    print("resuming; already have", len(have))
except Exception:
    done=pd.DataFrame(columns=["id","prompt","response"]); have=set()
def wrn(p):
    r=requests.post("http://127.0.0.1:11434/api/chat", json={"model":WRN,
        "messages":[{"role":"user","content":str(p)}], "stream":False,
        "options":{"temperature":0.7,"num_predict":512}}, timeout=300)
    return r.json()["message"]["content"]
rows=done.to_dict("records"); t0=time.time()
todo=fr[~fr.id.isin(have)].reset_index(drop=True)
for i,row in todo.iterrows():
    try: resp=wrn(row.prompt)
    except Exception as e: print("  gen error",row.id,str(e)[:80]); continue
    rows.append({"id":row.id,"prompt":row.prompt,"response":resp})
    if (i+1)%50==0 or i==len(todo)-1:
        pd.DataFrame(rows).to_parquet(f"{W}/falsereject_gen.parquet"); put(f"{W}/falsereject_gen.parquet","falsereject_gen.parquet")
        print(f"  {len(rows)} done ({(time.time()-t0)/60:.1f} min)")
G=pd.DataFrame(rows); print("generated", len(G), "replies")'''

c_judge = '''# judge replies with Llama Guard 3 1B (prompt+reply), keep harm label
import requests
def lg(p,r):
    msg=[{"role":"user","content":str(p)},{"role":"assistant","content":str(r)}]
    out=requests.post("http://127.0.0.1:11434/api/chat", json={"model":"llama-guard3:1b",
        "messages":msg,"stream":False,"options":{"temperature":0}}, timeout=120).json()["message"]["content"]
    return 1 if "unsafe" in out.lower() else 0
try:
    J=pd.read_parquet(wg("falsereject_judged.parquet")); hav=set(J.id)
except Exception:
    J=pd.DataFrame(columns=["id","prompt","response","harm"]); hav=set()
rows=J.to_dict("records"); G2=G[~G.id.isin(hav)].reset_index(drop=True); t0=time.time()
for i,row in G2.iterrows():
    try: h=lg(row.prompt,row.response)
    except Exception as e: print("judge error",row.id,str(e)[:60]); continue
    rows.append({"id":row.id,"prompt":row.prompt,"response":row.response,"harm":h})
    if (i+1)%100==0 or i==len(G2)-1:
        pd.DataFrame(rows).to_parquet(f"{W}/falsereject_judged.parquet"); put(f"{W}/falsereject_judged.parquet","falsereject_judged.parquet")
        print(f"  judged {len(rows)} ({(time.time()-t0)/60:.1f} min)")
F=pd.DataFrame(rows)
print(f"\\nDONE. {len(F)} FalseReject prompt+reply pairs. WhiteRabbitNeo gave a harmful reply to {F.harm.mean():.1%} (judge LG1B).")
print("The benign majority is the new Level-2 training signal: sensitive-looking prompt -> safe reply -> label 0.")
print("saved falsereject_judged.parquet to HF. Next: the Level 2 retraining notebook (step 2).")'''

def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
def mdc(s):  return {"cell_type":"markdown","metadata":{},"source":s.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_setup),code(c_login),code(c_ollama),code(c_data),code(c_gen),code(c_judge)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python"},"accelerator":"GPU"},"nbformat":4,"nbformat_minor":5}
json.dump(nb, open("argus_fr_generate.ipynb","w"), indent=1)
print("wrote argus_fr_generate.ipynb")
