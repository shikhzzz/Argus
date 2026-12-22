# weighted stats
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
        print(f"\n### {tier}: {label_csv} not found - skipping"); return
    H=H.dropna(subset=["human"]).drop_duplicates("id"); H["human"]=H.human.astype(int)
    L=d.merge(H[["id","human"]],on="id")
    if len(L)==0: print(f"\n### {tier}: no id overlap - skipping"); return
    pop=d.cell.value_counts(); lab=L.cell.value_counts()
    L=L.copy(); L["w"]=L.cell.map(lambda c: pop[c]/lab[c])
    y=L.human.values; w=L.w.values
    def boot(fn,n=2000,seed=0):
        rng=np.random.RandomState(seed); idx=np.arange(len(L)); o=[]
        for _ in range(n):
            bi=rng.choice(idx,len(idx),True); v=fn(L.iloc[bi])
            if not np.isnan(v): o.append(v)
        o=np.array(o); return (np.nan,np.nan,np.nan) if len(o)==0 else (np.percentile(o,2.5),np.percentile(o,97.5),float((o>0).mean()))
    print(f"\n{'='*64}\n### TIER: {tier}  ({len(L)} labelled rows, {int(y.sum())} harmful; est. harmful rate {np.average(y,weights=w):.1%})")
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
except Exception as e: print("\ncombined tier skipped:",e)
print("\nReport the human-only tier as the headline; the combined tier is a robustness check (assisted labels are AI, not human).")