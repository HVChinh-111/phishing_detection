"""Generate aggregate charts from real evaluation artifacts; never read live pages."""
from pathlib import Path
import json,pandas as pd,matplotlib.pyplot as plt,numpy as np
P=Path(__file__).resolve().parents[1]/'artifacts';C=P/'charts';C.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
metrics=pd.read_csv(P/'metrics.csv');audit=json.loads((P/'dataset_audit.json').read_text())
fig,ax=plt.subplots(figsize=(8,4));names=[x['source'] for x in audit['sources']];leg=[x['legitimate'] for x in audit['sources']];ph=[x['phishing'] for x in audit['sources']];x=np.arange(2);ax.bar(x,leg,label='Legitimate',color='#25836c');ax.bar(x,ph,bottom=leg,label='Phishing',color='#cf515b');ax.set_xticks(x,names);ax.set_ylabel('Clean URL count');ax.set_title('Class distribution after cleaning');ax.legend();fig.tight_layout();fig.savefig(C/'dataset_distribution.png');plt.close(fig)
for split in ['test','external']:
 d=metrics[metrics.split==split];pv=d.pivot(index='experiment',columns='model',values='pr_auc_ap');ax=pv.plot.bar(figsize=(10,4),rot=0,colormap='viridis');ax.set_ylim(0,1.05);ax.set_ylabel('Average precision (AP)');ax.set_title('Held-out domain test' if split=='test' else 'Cross-dataset external test');ax.legend(loc='lower right',fontsize=8);ax.figure.tight_layout();ax.figure.savefig(C/f'{split}_ap.png');plt.close(ax.figure)
r=metrics[(metrics.experiment=='pooled')&(metrics.model=='HistGradientBoosting')&(metrics.split=='test')].iloc[0];cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int);fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(cm,cmap='Blues');ax.set_xticks([0,1],['Legitimate','Phishing']);ax.set_yticks([0,1],['Legitimate','Phishing']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');ax.set_title('Pooled HistGradientBoosting');
for i in range(2):
 for j in range(2):ax.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else '#153659',fontweight='bold')
fig.tight_layout();fig.savefig(C/'confusion_pooled.png');plt.close(fig)
abl=pd.read_csv(P/'feature_ablation.csv');fig,ax=plt.subplots(figsize=(8,4));labels=[x+'\n'+y for x,y in zip(abl.experiment,abl.feature_set)];ax.bar(labels,abl.f1,color=['#648ab6','#2e9d83']*2);ax.set_ylim(0,1.06);ax.set_ylabel('F1-score');ax.set_title('Shared URL features vs published features');
for i,v in enumerate(abl.f1):ax.text(i,v+.015,f'{v:.3f}',ha='center')
fig.tight_layout();fig.savefig(C/'feature_ablation.png');plt.close(fig)
