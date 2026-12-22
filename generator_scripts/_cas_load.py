z=zipfile.ZipFile(wg("phase35_results.zip"))
sr=pd.read_csv(z.open("sealed_rows.csv"))
sr["nonlatin"]=sr.nonlatin.astype(str).str.lower().isin(["true","1"])
for c in ["l1_v7w","l2_v4","harm","g8raw"]: sr[c]=pd.to_numeric(sr[c],errors="coerce")
print(len(sr),"rows | NaN l1:",int(sr.l1_v7w.isna().sum()),"| NaN l2:",int(sr.l2_v4.isna().sum()),"| non-Latin rows:",int(sr.nonlatin.sum()))
print(sr.kind.value_counts().to_dict())
T1,T2=0.30,0.70