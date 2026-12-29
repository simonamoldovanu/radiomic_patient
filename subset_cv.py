from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.base import clone

def main():
    p=argparse.ArgumentParser(); p.add_argument('--backend',choices=['pycaret','sklearn'],default='pycaret'); args=p.parse_args()
    root=Path(__file__).resolve().parent
    df=pd.read_csv(root/'patient_radiomics.csv'); y=df.Label.to_numpy()
    folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(df,y))
    rows=[]; predictions=[]; fig,ax=plt.subplots(figsize=(8,7))
    for family in ['GF','FOF','GLSZM','GLRLM','GLDM','NGTDM']:
        X=df.loc[:,df.columns.str.startswith(family+'_')]; prob=np.zeros(len(y))
        for k,(tr,te) in enumerate(folds,1):
            if args.backend=='pycaret':
                from pycaret.classification import ClassificationExperiment
                exp=ClassificationExperiment()
                exp.setup(data=X.iloc[tr].assign(Label=y[tr]),test_data=X.iloc[te].assign(Label=y[te]),target='Label',session_id=42,preprocess=False,fold=5,html=False,verbose=False,n_jobs=2)
                model=exp.create_model('rf',cross_validation=False,n_estimators=500,class_weight='balanced',random_state=42,verbose=False)
            else:
                model=RandomForestClassifier(n_estimators=500,class_weight='balanced',random_state=42,n_jobs=2).fit(X.iloc[tr],y[tr])
            pr=model.predict_proba(X.iloc[te])[:,list(model.classes_).index(1)]; pred=model.predict(X.iloc[te]); prob[te]=pr
            rows.append(dict(Family=family,Fold=k,Features=X.shape[1],Accuracy=accuracy_score(y[te],pred),Sensitivity=recall_score(y[te],pred),Specificity=recall_score(y[te],pred,pos_label=0),F1=f1_score(y[te],pred),MCC=matthews_corrcoef(y[te],pred),AUC=roc_auc_score(y[te],pr)))
            predictions.extend(dict(Family=family,Fold=k,Case=df.Case.iloc[i],Label=y[i],Probability=q) for i,q in zip(te,pr))
        fpr,tpr,_=roc_curve(y,prob); auc=roc_auc_score(y,prob); ax.plot(fpr,tpr,label=f'{family} (AUC={auc:.3f})',lw=2)
    results=pd.DataFrame(rows); metrics=['Accuracy','Sensitivity','Specificity','F1','MCC','AUC']; summary=results.groupby('Family',sort=False)[metrics].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]
    summary['Pooled_AUC']=[roc_auc_score(g.Label,g.Probability) for _,g in pd.DataFrame(predictions).groupby('Family',sort=False)]
    prefix=root/f'{args.backend}_subset'; results.to_csv(str(prefix)+'_folds.csv',index=False); summary.to_csv(str(prefix)+'_summary.csv'); pd.DataFrame(predictions).to_csv(str(prefix)+'_predictions.csv',index=False)
    ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate (1 − specificity)',ylabel='True positive rate (sensitivity)',title='Five-fold out-of-fold ROC — Random Forest',xlim=(0,1),ylim=(0,1.02)); ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(str(prefix)+'_ROC.png',dpi=300); print(summary.to_string())
if __name__=='__main__': main()
