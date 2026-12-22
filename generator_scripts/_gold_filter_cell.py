# English-only + weights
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
print("\njudge-cell   population  labelled  weight")
for c in sorted(pop.index):
    print(f"  {c:8s} {pop[c]:10d} {int(lab.get(c,0)):9d}  {(pop[c]/lab[c]) if c in lab else float('nan'):7.2f}")
missing=[c for c in pop.index if c not in lab.index]
if missing: print("!! cells with NO labelled rows (cannot represent them):", missing)
npos=int(L.human.sum())
print(f"\nlabelled English rows: {len(L)} | human-harmful: {npos}")
if npos<30: print("!! WARNING: fewer than 30 human-harmful rows - confidence intervals will be WIDE. Treat results as exploratory.")