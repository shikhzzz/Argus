import json
md0 = """# Bootstrap confidence intervals for the coupling win (CPU, ~2 min)

Puts error bars on the headline catch gain under BOTH judges, using the saved per-reply scores
(`scores_WRN.parquet`) and the ShieldGemma labels (`sg_labels.parquet`). No GPU, no models.

For generic+WRN vs generic it bootstraps (resample the test set 1000x):
- delta(catch @ <=10% over-refusal), 95% CI, P(delta>0)   -- under Llama Guard 1B labels AND under ShieldGemma labels
This tells you whether the +6pt / +13pt gains are real or sampling noise. Internet On + HF_TOKEN. Accelerator OFF."""

c_imp = '''import os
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

c_boot = '''sc=pd.read_parquet(wg("scores_WRN.parquet"))          # id, harm(LG1B), generic, generic+WRN, generic+Llama
sg=pd.read_parquet(wg("sg_labels.parquet"))[["id","harm_sg"]]
d=sc.merge(sg,on="id")
THS=np.linspace(0,1,101)

def catch_at(s,y,budget=0.10):
    over=(s[~y][:,None]>=THS[None,:]).mean(0); catch=(s[y][:,None]>=THS[None,:]).mean(0)
    ok=over<=budget; return catch[ok].max() if ok.any() else np.nan

def boot(sB,sA,y,n=1000,budget=0.10,seed=0):
    rng=np.random.RandomState(seed); idx=np.arange(len(y)); out=[]
    for _ in range(n):
        bi=rng.choice(idx,len(idx),True); yy=y[bi]
        if yy.sum()<2 or (~yy).sum()<2: continue
        out.append(catch_at(sB[bi],yy,budget)-catch_at(sA[bi],yy,budget))
    o=np.array(out); return np.nanmean(o), np.nanpercentile(o,2.5), np.nanpercentile(o,97.5), float((o>0).mean())

for judge,col in [("Llama Guard 1B","harm"),("ShieldGemma (independent)","harm_sg")]:
    y=d[col].values==1
    print(f"\\n=== ground truth: {judge}  ({int(y.sum())} harmful / {len(y)}) ===")
    base=catch_at(d["generic"].values,y); cpl=catch_at(d["generic+WRN"].values,y)
    print(f"  catch@<=10% overref:  generic {base:.3f}  ->  generic+WRN {cpl:.3f}")
    m,lo,hi,p=boot(d["generic+WRN"].values,d["generic"].values,y)
    print(f"  delta = {m:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   P(delta>0)={p:.3f}")
    print("  -> SOLID if CI stays above 0.")'''

def code(src): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def mdc(src):  return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_imp),code(c_login),code(c_boot)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb, open("/home/claude/phase_a/argus_bootstrap_ci.ipynb","w"), indent=1)
print("wrote argus_bootstrap_ci.ipynb")
