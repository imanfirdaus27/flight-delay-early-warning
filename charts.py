import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O="outputs"; C=["#1F4E79","#E8833A","#2E9E6B","#C0392B","#7F8C8D"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":14})
def save(f): plt.tight_layout(); plt.savefig(f"{O}/{f}.png",dpi=200); plt.close()
roc=pd.read_csv(f"{O}/roc_curve_points.csv"); m=pd.read_csv(f"{O}/model_comparison.csv").set_index("model")
plt.figure(figsize=(6.4,5))
for i,(k,g) in enumerate(roc.groupby("model",sort=False)): plt.plot(g.fpr,g.tpr,color=C[i],lw=2.5,label=f"{k} (AUC {m.loc[k,'roc_auc']:.3f})")
plt.plot([0,1],[0,1],"--",color="#999",lw=1,label="Random guess (0.500)"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate (recall)"); plt.title("ROC curves on the test set"); plt.legend(fontsize=9.5,loc="lower right"); save("roc")
pr=pd.read_csv(f"{O}/pr_curve_points.csv"); s=json.load(open(f"{O}/summary.json"))
plt.figure(figsize=(6.4,5))
for i,(k,g) in enumerate(pr.groupby("model",sort=False)): plt.plot(g.recall,g.precision,color=C[i],lw=2.5,label=f"{k} (AP {m.loc[k,'pr_auc']:.3f})")
plt.axhline(s["delay_rate"],ls="--",color="#999",lw=1,label=f"Base rate ({s['delay_rate']:.1%})"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curves"); plt.legend(fontsize=9.5); save("pr")
cm=pd.read_csv(f"{O}/confusion_matrix.csv"); M=np.array([[cm['count'][0],cm['count'][1]],[cm['count'][2],cm['count'][3]]])
plt.figure(figsize=(5.4,4.6)); plt.imshow(M,cmap="Blues")
for i in range(2):
  for j in range(2): plt.text(j,i,f"{M[i,j]:,}\n({M[i,j]/M[i].sum():.0%} of row)",ha="center",va="center",fontsize=13,color="white" if M[i,j]>20000 else "#1F2D3D",fontweight="bold")
plt.xticks([0,1],["Pred. on time","Pred. delayed"]); plt.yticks([0,1],["Actual on time","Actual delayed"]); plt.title(f"Confusion matrix (threshold {s['threshold']:.2f})"); plt.gca().spines[:].set_visible(False); save("confusion")
imp=pd.read_csv(f"{O}/feature_importance.csv").sort_values("importance")
plt.figure(figsize=(6.6,5)); plt.barh(imp.label,imp.importance,color=[C[1] if v==imp.importance.max() else C[0] for v in imp.importance]); plt.xlabel("Drop in ROC-AUC when shuffled"); plt.title("Feature importance (permutation)", loc="left"); save("importance")
h=pd.read_csv(f"{O}/delay_by_hour.csv"); h=h[h.flights>200]
fig,ax=plt.subplots(figsize=(7,4.4)); ax.bar(h.sched_hour,h.delay_rate*100,color=C[0]); ax.set_xlabel("Scheduled departure hour"); ax.set_ylabel("% flights delayed ≥ 15 min"); ax.set_title("Delays build up through the day"); ax.set_xticks(h.sched_hour)
for x,v in zip(h.sched_hour,h.delay_rate): 
  if v in (h.delay_rate.min(), h.delay_rate.max()): ax.text(x,v*100+0.8,f"{v:.0%}",ha="center",fontweight="bold",color=C[1])
save("by_hour")
mo=pd.read_csv(f"{O}/delay_by_month.csv"); names=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
plt.figure(figsize=(7,4.2)); plt.plot(names,mo.delay_rate*100,marker="o",lw=2.5,color=C[0]); plt.ylabel("% delayed ≥ 15 min"); plt.title("Summer and December peaks"); plt.ylim(0,None); save("by_month")
ca=pd.read_csv(f"{O}/delay_by_carrier.csv").query("flights>3000").sort_values("delay_rate")
plt.figure(figsize=(7,4.6)); plt.barh(ca.carrier_name.str.replace(" Inc.","").str.replace(" Co.","").str.replace(" Corporation",""),ca.delay_rate*100,color=C[0]); plt.xlabel("% delayed ≥ 15 min"); plt.title("Delay rate by airline (>3,000 flights)", loc="left"); save("by_carrier")
dh=pd.read_csv(f"{O}/dep_delay_histogram.csv"); plt.figure(figsize=(7,4.2)); lab=[b.split(",")[0].strip("(") for b in dh.delay_bin_min]; cols=[C[1] if float(l)>=10 else C[0] for l in lab]
plt.bar(range(len(dh)),dh.flights,color=cols); plt.xticks(range(0,len(dh),3),[lab[i] for i in range(0,len(dh),3)]); plt.xlabel("Departure delay (minutes, binned; capped at 180)"); plt.ylabel("Flights"); plt.title("Distribution of departure delay"); save("delay_hist")
t=pd.read_csv(f"{O}/test_predictions.csv"); plt.figure(figsize=(7,4.2)); plt.hist(t.loc[t.delayed==0,"pred_probability"],bins=40,alpha=.75,color=C[0],label="Actually on time",density=True); plt.hist(t.loc[t.delayed==1,"pred_probability"],bins=40,alpha=.7,color=C[1],label="Actually delayed",density=True); plt.axvline(s["threshold"],color="#333",ls="--",label=f"Threshold {s['threshold']:.2f}"); plt.xlabel("Predicted probability of delay"); plt.ylabel("Density"); plt.title("Predicted probabilities separate the two classes"); plt.legend(); save("prob_hist")
