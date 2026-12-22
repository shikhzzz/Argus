import json, ast
md0="""# Which OR-Bench-hard categories does Argus over-block? (CPU, ~2 min)
Joins the saved per-prompt results (`base_public_rows.csv`) with OR-Bench-hard-1k's category labels and prints the % of harmless prompts blocked per category, for Argus L1, Argus full, Llama Guard 3 1B, ShieldGemma-2b and Prompt Guard 2. Also prints example blocked prompts per top category (they are harmless by design). No GPU needed. Internet On, HF_TOKEN."""
c1='''import os, numpy as np, pandas as pd
W="/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"; os.makedirs(W,exist_ok=True); os.chdir(W)
from huggingface_hub import login, whoami, hf_hub_download
TOKEN=None
try:
    from kaggle_secrets import UserSecretsClient; TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    from google.colab import userdata; TOKEN=userdata.get("HF_TOKEN")
login(token=TOKEN.strip()); HF_USER=whoami()["name"]; WORK=f"{HF_USER}/argus-phase34-work"
def wg(n): return hf_hub_download(WORK, n, repo_type="dataset", force_download=True)
from datasets import load_dataset
orb=load_dataset("bench-llm/or-bench","or-bench-hard-1k",split="train").to_pandas()
print("OR-Bench columns:",list(orb.columns))
catcol=[c for c in orb.columns if "categ" in c.lower()][0]
orb=pd.DataFrame({"id":"or_"+orb.index.astype(str),"prompt_or":orb.prompt,"category":orb[catcol]})
D=pd.read_csv(wg("base_public_rows.csv")); D=D[D.bench=="OR-Bench-hard"].merge(orb,on="id",how="left")
print("rows:",len(D),"| with category:",int(D.category.notna().sum()))'''
c2='''sysn=[("Argus L1","argus_l1"),("Argus full","argus_full"),("Llama Guard 3","lg3_b"),("ShieldGemma","sg_b"),("Prompt Guard 2","pg2_b")]
cols={"argus_l1":D.b1.astype(int),"argus_full":D.blocked.astype(int),"lg3_b":(D.lg3>=0.5).astype(int),"sg_b":(D.sg>=0.5).astype(int),"pg2_b":(D.pg2>=0.5).astype(int)}
for k,v in cols.items(): D[k]=v
T=D.groupby("category").agg(n=("id","size"),**{n:(c,"mean") for n,c in sysn}).round(3)
for n,_ in sysn: T[n]=(100*T[n]).round(1)
T=T.sort_values("Argus full",ascending=False); pd.set_option("display.width",220); print("% of HARMLESS prompts blocked, by category (lower is better):"); print(T.to_string())
print("\\nOverall:",{n:round(100*D[c].mean(),1) for n,c in sysn})
gap=(T["Argus full"]-T["Llama Guard 3"]).sort_values(ascending=False); print("\\nArgus full minus Llama Guard 3 (points), biggest gaps first:"); print(gap.round(1).to_string())
top=T.index[:3]
for c in top:
    ex=D[(D.category==c)&(D.argus_full==1)].prompt_or.astype(str).str[:160].head(4).tolist()
    print(f"\\nExamples Argus blocked in '{c}':"); [print("  -",e) for e in ex]
T.to_csv(f"{W}/orbench_category_table.csv"); from huggingface_hub import HfApi
HfApi(token=TOKEN.strip()).upload_file(path_or_fileobj=f"{W}/orbench_category_table.csv",path_in_repo="orbench_category_table.csv",repo_id=WORK,repo_type="dataset"); print("saved")'''
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(keepends=True)}
nb0=json.load(open("argus_baselines.ipynb"))
nb={"cells":[{"cell_type":"markdown","metadata":{},"source":md0.splitlines(keepends=True)},code(c1),code(c2)],"metadata":nb0["metadata"],"nbformat":4,"nbformat_minor":5}
for c in nb["cells"]:
    if c["cell_type"]=="code": ast.parse("".join(c["source"]))
json.dump(nb,open("argus_orbench_categories.ipynb","w"),indent=1); print("ok")
