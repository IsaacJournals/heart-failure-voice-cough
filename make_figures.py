import pandas as pd,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score,roc_curve,precision_recall_curve,average_precision_score,confusion_matrix
R='results';O='figures/'  # folder with the run outputs; output folder
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
r=pd.read_csv(R+'/predictions/all_predictions.csv');r['pred']=(r.p>=r.thr).astype(int)
AG=r.groupby(['model','pid'],as_index=False).agg(y=('y','first'),p=('p','mean'),vote=('pred','mean'));AG['pred']=(AG.vote>=.5).astype(int)
q=pd.read_csv(R+'/data_audit/audio_qc.csv')
cough=set(q[q['mod']=='cough'].pid);allp=set(q.pid);tamil=allp-cough
def g(m,sub=None):
    s=AG[AG.model==m]
    if sub=='en': s=s[~s.pid.isin(tamil)]
    if sub=='ta': s=s[s.pid.isin(tamil)]
    return s
assert len(tamil)==100 and g('proposed|fusion','ta').y.sum()==50
def save(n): plt.savefig(O+n+'.png',dpi=300,bbox_inches='tight');plt.close()
# --- diagrams
def box(ax,x,y,w,h,t,c='#e8f0fa',fs=8.5):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=0.012',fc=c,ec='#2b4c7e',lw=1))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs*0.92,linespacing=1.35)
def arr(ax,x1,y1,x2,y2): ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#333',lw=1,shrinkA=0,shrinkB=0))
def canvas(h=4): 
    f,ax=plt.subplots(figsize=(7,h));ax.set_xlim(0,1);ax.set_ylim(-.01,1);ax.axis('off');return ax
ax=canvas(5.2)
box(ax,.25,.88,.5,.09,'Recordings: 1084 WAV files, 592 patients\n592 voice (171 HF), 492 cough (121 HF)','#f2f2f2')
box(ax,.25,.73,.5,.09,'Preprocessing: 16 kHz mono, offset removal,\nsilence trimming, peak normalisation')
box(ax,.02,.55,.29,.11,'Handcrafted features\nMFCC, delta, spectral,\nZCR, RMS (64 values)')
box(ax,.355,.55,.29,.11,'Frozen pretrained\nembeddings\nwav2vec 2.0, HuBERT, AST')
box(ax,.69,.55,.29,.11,'Log-Mel segments\n2.0 s, 64 bands,\nup to 8 per patient')
box(ax,.02,.36,.29,.10,'LR, SVM, LightGBM')
box(ax,.355,.36,.29,.10,'LR, SVM')
box(ax,.69,.36,.29,.10,'Proposed Rolling CNN TCN\nfusion network and ablations')
box(ax,.18,.19,.64,.10,'Repeated patient level cross validation (5 folds x 5 repeats)\nmodel selection and threshold from training side predictions only','#fdf0d5')
box(ax,.18,.03,.64,.10,'Patient level metrics, bootstrap intervals, paired tests,\nconfound, subgroup, language and matched analyses','#e6f4e6')
arr(ax,.5,.88,.5,.825)
for x in (.165,.5,.835): arr(ax,.5,.73,x,.665);arr(ax,x,.55,x,.465)
for x in (.165,.5,.835): arr(ax,x,.36,.5 if x==.5 else (.3 if x<.5 else .7),.295)
arr(ax,.5,.19,.5,.135);save('f1_workflow')
ax=canvas(5.6)
for x,n in ((.02,'Voice'),(.52,'Cough')):
    y=.91
    steps=[f'{n} log-Mel segments (up to 8 x 64 x 201)','Conv 4x4, stride 4 + residual block','Conv 2x2, stride 2 + residual block\nglobal average pooling','Rolling transfer from previous segment','Efficient channel attention','Dilated temporal convolutions (1, 2, 4)','Attention pooling']
    for i,s in enumerate(steps):
        box(ax,x,y,.34,.065,s,fs=7.6)
        if i<len(steps)-1: arr(ax,x+.17,y,x+.17,y-.028)
        y-=.093
    box(ax,x+.355,.36,.11,.14,'Biomarker\nbranch\n64 to d','#fdf0d5',7.6)
    box(ax,x+.08,.22,.34,.07,f'{n} embedding (2d)\nprojected to d','#e6f4e6',7.6)
    arr(ax,x+.17,.352,x+.22,.295);arr(ax,x+.41,.36,x+.32,.295)
box(ax,.25,.10,.5,.065,'Gated fusion: g * voice + (1 - g) * cough','#f8e1e1',8.5)
box(ax,.27,.01,.46,.06,'Dropout, linear, sigmoid: HF score','#f2f2f2',8.5)
arr(ax,.27,.22,.4,.17);arr(ax,.77,.22,.6,.17);arr(ax,.5,.10,.5,.07);save('f2_network')
ax=canvas(3.4)
box(ax,.02,.72,.96,.18,'All 592 patients, stratified into 5 outer folds; repeated 5 times with different shuffles','#f2f2f2',9)
for i in range(5): box(ax,.02+i*.195,.47,.18,.13,'Test' if i==0 else 'Train','#f8e1e1' if i==0 else '#e8f0fa',9)
box(ax,.215,.21,.765,.16,'Training patients only: inner 4-fold out-of-fold scores (baselines)\nor 80/20 fit and validation split (networks)','#fdf0d5')
box(ax,.215,.01,.765,.12,'Choose model, settings and decision threshold, then score the test fold once','#e6f4e6')
arr(ax,.5,.72,.5,.61);arr(ax,.6,.47,.6,.38);arr(ax,.6,.21,.6,.14);save('f3_cv')
# --- results
SHOW=[('selected_baseline|voice','Selected baseline, voice'),('selected_baseline|fusion','Selected baseline, voice+cough'),('proposed|voice','Proposed network, voice'),('proposed|fusion','Proposed network, voice+cough'),('confound_age_sex_only|all','Age and sex only'),('confound_recording_properties_only|all','Recording properties only')]
for kind in ('roc','pr'):
    plt.figure(figsize=(6,5))
    for m,l in SHOW:
        s=g(m)
        if kind=='roc': a,b,_=roc_curve(s.y,s.p);plt.plot(a,b,label=f'{l} (AUC {roc_auc_score(s.y,s.p):.3f})')
        else: pr,rc,_=precision_recall_curve(s.y,s.p);plt.plot(rc,pr,label=f'{l} (AUPRC {average_precision_score(s.y,s.p):.3f})')
    if kind=='roc': plt.plot([0,1],[0,1],'k--',lw=.8);plt.xlabel('False positive rate');plt.ylabel('True positive rate')
    else: plt.xlabel('Recall');plt.ylabel('Precision')
    plt.legend(fontsize=7.5);save('f4_'+kind)
plt.figure(figsize=(6,5))
for m,l in SHOW[:4]:
    s=g(m);b=pd.qcut(s.p,8,duplicates='drop');t=s.groupby(b,observed=True)[['p','y']].mean();plt.plot(t.p,t.y,'o-',label=l)
plt.plot([0,1],[0,1],'k--',lw=.8);plt.xlabel('Mean predicted score');plt.ylabel('Observed heart failure fraction');plt.legend(fontsize=8);save('f6_cal')
f,axs=plt.subplots(2,2,figsize=(6.4,5.8))
for ax,(m,l) in zip(axs.flat,SHOW[:4]):
    s=g(m);c=confusion_matrix(s.y,s.pred,labels=[0,1]);ax.imshow(c,cmap='Blues')
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{c[i,j]}\n{100*c[i,j]/c[i].sum():.1f}%',ha='center',va='center',color='white' if c[i,j]>c.max()/2 else 'black')
    ax.set_xticks([0,1],['Normal','HF']);ax.set_yticks([0,1],['Normal','HF']);ax.set_title(l,fontsize=8.5);ax.set_xlabel('Predicted');ax.set_ylabel('Actual')
plt.tight_layout();save('f7_cm')
# models
s=pd.read_csv(R+'/tables/summary_metrics.csv').set_index('model')
nm={'handcrafted':'Handcrafted','wav2vec2':'wav2vec 2.0','hubert':'HuBERT','ast':'AST'}
ms=[f'{a}-{k}' for a,ks in (('handcrafted',['lr','svm','lgbm']),('wav2vec2',['lr','svm']),('hubert',['lr','svm']),('ast',['lr','svm'])) for k in ks]
lab=[f"{nm[m.split('-')[0]]} {m.split('-')[1].upper().replace('LGBM','LightGBM')}" for m in ms]
plt.figure(figsize=(7,4));x=np.arange(len(ms))
for i,(sc,l) in enumerate((('voice','Voice'),('cough','Cough'),('fusion','Voice+cough'))):
    v=s.loc[[f'{m}|{sc}' for m in ms]];plt.bar(x+(i-1)*.27,v.auc,.27,label=l,yerr=[v.auc-v.auc_lo,v.auc_hi-v.auc],capsize=1.5,error_kw=dict(lw=.7))
plt.ylim(.5,1);plt.xticks(x,lab,rotation=35,ha='right');plt.ylabel('AUC');plt.legend(ncol=3,fontsize=8);save('f8_models')
# language
L=[('selected_baseline|voice','Selected voice'),('selected_baseline|fusion','Selected\nvoice+cough'),('proposed|voice','Proposed voice'),('proposed|fusion','Proposed\nvoice+cough'),('confound_age_sex_only|all','Age and sex'),('confound_recording_properties_only|all','Recording\nproperties')]
rows=[]
plt.figure(figsize=(7,3.8));x=np.arange(len(L))
for i,(sub,l) in enumerate(((None,'All (592)'),('en','English (492)'),('ta','Tamil (100)'))):
    v=[roc_auc_score(g(m,sub).y,g(m,sub).p) for m,_ in L];rows.append(v);plt.bar(x+(i-1)*.27,v,.27,label=l)
plt.axhline(.5,color='k',lw=.8,ls='--');plt.ylim(0,1.12);plt.xticks(x,[l for _,l in L],fontsize=8);plt.ylabel('AUC');plt.legend(ncol=3,fontsize=8);save('f9_lang')
for (m,_),a,b,c in zip(L,*rows): print(m,round(a,3),round(b,3),round(c,3))
# ablation
c=pd.read_csv(R+'/tables/comparisons.csv');h=c[c.family=='H3']
labs={'no_biomarker':'Biomarker branch','no_gate':'Gate','no_rolling':'Rolling transfer','no_tcn':'Temporal convolution','no_eca':'Channel attention','no_convnext':'ConvNeXt-style block'}
plt.figure(figsize=(6,3.4));y=np.arange(len(h))[::-1]
plt.errorbar(h['diff'],y,xerr=[h['diff']-h.lo,h.hi-h['diff']],fmt='o',capsize=3,color='#2b4c7e');plt.axvline(0,color='k',lw=.8,ls='--')
plt.yticks(y,[labs[a.split('|')[0]] for a in h.b]);plt.xlabel('AUC of full network minus AUC without component (95% CI)');save('f10_ablation')
# duration
plt.figure(figsize=(6.4,3.2))
v=q[q['mod']=='voice']
plt.hist([v[v.y==0].seconds,v[v.y==1].seconds],bins=np.arange(0,32,2),density=True,label=['Normal','Heart failure'])
plt.xlabel('Voice recording length after trimming (s)');plt.ylabel('Density');plt.legend();save('f11_dur')
for sub,ids in (('en',allp-tamil),('ta',tamil)):
    print(sub,v[v.pid.isin(ids)].groupby('y').seconds.describe())
# per fold
pf=pd.read_csv(R+'/tables/per_fold_metrics.csv')
for m,_ in L[:4]:
    d=pf[pf.model==m];print(m,len(d),round(d.auc.mean(),3),round(d.auc.std(),3),round(d.auc.min(),3),round(d.auc.max(),3),round(d.accuracy.mean(),3),round(d.accuracy.std(),3))
for m,_ in SHOW: print(m,confusion_matrix(g(m).y,g(m).pred).ravel())
