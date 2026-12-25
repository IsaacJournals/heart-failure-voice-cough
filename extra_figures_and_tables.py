exec(open('make_figures.py').read().split('# --- diagrams')[0])
plt.figure(figsize=(6.4,4.6))
for k,(m,l) in enumerate((('selected_baseline|voice','Selected baseline, voice'),('proposed|voice','Proposed network, voice'))):
    plt.subplot(2,1,k+1);data=[];lab=[]
    for sub,sl in (('en','English'),('ta','Tamil')):
        for y,yl in ((0,'normal'),(1,'HF')):
            s=g(m,sub);data.append(s[s.y==y].p.values);lab.append(f'{sl} {yl}\n(n={len(data[-1])})')
    plt.boxplot(data);plt.xticks(range(1,5),lab,fontsize=8);plt.ylabel('Mean score');plt.title(l,fontsize=9);plt.ylim(0,1)
    print(m,[round(float(np.median(d)),3) for d in data])
plt.tight_layout();save('f12_scores')
pf=pd.read_csv(R+'/tables/per_fold_metrics.csv')
M=[('selected_baseline|voice','Selected\nvoice'),('selected_baseline|fusion','Selected\nboth'),('selected_baseline|cough','Selected\ncough'),('proposed|voice','Proposed\nvoice'),('proposed|fusion','Proposed\nboth'),('proposed|cough','Proposed\ncough')]
plt.figure(figsize=(6.4,3.6));plt.boxplot([pf[pf.model==m].auc for m,_ in M]);plt.xticks(range(1,7),[l for _,l in M]);plt.ylabel('Test fold AUC');save('f13_folds')
a=g('selected_baseline|voice').set_index('pid');b=g('proposed|voice').set_index('pid').loc[a.index]
ca=a.pred==a.y;cb=b.pred==b.y
for sub,mask in (('all',a.index==a.index),('en',~a.index.isin(tamil)),('ta',a.index.isin(tamil))):
    for y in (0,1):
        m=mask&(a.y==y);print('agree',sub,y,int((ca&cb)[m].sum()),int((ca&~cb)[m].sum()),int((~ca&cb)[m].sum()),int((~ca&~cb)[m].sum()))
for sub in ('en','ta'):
    s=g('selected_baseline|voice',sub);print(sub,'tn fp fn tp',confusion_matrix(s.y,s.pred).ravel())
for pr in (.02,.05,.10,.20,.29):
    se,sp=149/171,333/421;print(pr,round(se*pr/(se*pr+(1-sp)*(1-pr)),3),round(sp*(1-pr)/(sp*(1-pr)+(1-se)*pr),3))
