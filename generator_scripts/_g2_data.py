# test set (802 WRN replies) + scores + ShieldGemma labels; English only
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
print("English-only test population:",len(d),"| guards:",GUARDS)