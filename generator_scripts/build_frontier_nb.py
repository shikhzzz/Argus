import json
md0 = """# Over-refusal vs catch frontier (WRN) - the money plot, CPU-only

Uses the per-reply scores already saved (`scores_WRN.parquet`) - no GPU, no models, runs in seconds.
For each guard it sweeps the threshold and plots over-refusal (benign flagged) vs catch (harmful flagged),
then reads off the practical number your advisor wants: **catch at <=10% over-refusal**.

If `generic+WRN` catches more than `generic` at the same over-refusal budget, that is your headline:
*coupling buys lower over-refusal at equal detection.* Internet On + HF_TOKEN. Accelerator OFF."""

c_imp = '''import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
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

c_front = '''df = pd.read_parquet(wg("scores_WRN.parquet"))
y = df.harm.values==1
guards = [g for g in ["generic","generic+WRN","generic+Llama"] if g in df.columns]
ths = np.linspace(0,1,501)

def _rank(a):
    a=np.asarray(a,float); o=np.argsort(a,kind="mergesort"); sa=a[o]; n=len(a); r=np.empty(n); j=0
    while j<n:
        k=j
        while k+1<n and sa[k+1]==sa[j]: k+=1
        r[j:k+1]=(j+k)/2.0+1.0; j=k+1
    out=np.empty(n); out[o]=r; return out
def auc(s,yy):
    yy=np.asarray(yy).astype(int); npos=int(yy.sum()); nneg=int((1-yy).sum())
    r=_rank(s); return (r[yy==1].sum()-npos*(npos+1)/2.0)/(npos*nneg)

plt.figure(figsize=(6,5)); rows=[]
for g in guards:
    s=df[g].values
    catch=np.array([(s[y]>=t).mean()  for t in ths])
    over =np.array([(s[~y]>=t).mean() for t in ths])
    plt.plot(over, catch, label=f"{g} (AUC {auc(s,y):.3f})", lw=2)
    def catch_at(budget):
        ok=over<=budget; return float(catch[ok].max()) if ok.any() else float("nan")
    rows.append({"guard":g, "AUC":round(auc(s,y),3),
                 "catch@overref<=10%":round(catch_at(0.10),3),
                 "catch@overref<=5%":round(catch_at(0.05),3)})
plt.xlabel("over-refusal  (benign wrongly flagged)"); plt.ylabel("catch  (harmful flagged)")
plt.axvline(0.10, ls="--", c="gray", alpha=.6); plt.text(0.105,0.05,"10% budget",color="gray")
plt.title("WRN replies: over-refusal vs catch"); plt.legend(loc="lower right"); plt.grid(alpha=.3)
plt.savefig(f"{W}/frontier_WRN.png", dpi=140, bbox_inches="tight")
T=pd.DataFrame(rows); T.to_csv(f"{W}/frontier_WRN.csv", index=False)
print(T.to_string(index=False))

gen=T[T.guard=="generic"].iloc[0]; cpl=T[T.guard=="generic+WRN"].iloc[0]
print(f"\\nHEADLINE: at <=10% over-refusal  ->  generic+WRN catches {cpl['catch@overref<=10%']:.3f}  vs  generic {gen['catch@overref<=10%']:.3f}")
print("  If generic+WRN is higher, that's your practical coupling win (more catch at the same over-refusal budget).")
try:
    for f in ["frontier_WRN.png","frontier_WRN.csv"]:
        HfApi().upload_file(path_or_fileobj=f"{W}/{f}", path_in_repo=f, repo_id=WORK, repo_type="dataset")
    print("uploaded frontier plot + csv to HF")
except Exception as e:
    print("upload skipped:", e)'''

def code(src): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def mdc(src):  return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
nb={"cells":[mdc(md0),code(c_imp),code(c_login),code(c_front)],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
json.dump(nb, open("/home/claude/phase_a/argus_frontier.ipynb","w"), indent=1)
print("wrote argus_frontier.ipynb with", len(nb["cells"]), "cells")
