from pathlib import Path
from itertools import combinations
from functools import partial
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from cvxopt import matrix, solvers
from sklearn.datasets import make_blobs,make_moons,make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from svm_models import LinearSVM,DualSVM,linear_kernel,poly_kernel,rbf_kernel
OUT=Path('results');OUT.mkdir(exist_ok=True)
def save(name,df):df.to_csv(OUT/(name+'.csv'),index=False);display(df)
def boundary(ax,model,X,y,title):
 x=np.linspace(X[:,0].min()-.5,X[:,0].max()+.5,130);v=np.linspace(X[:,1].min()-.5,X[:,1].max()+.5,130)
 xx,yy=np.meshgrid(x,v);z=model.decision_function(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
 ax.contourf(xx,yy,z>=0,levels=[-.5,.5,1.5],cmap='coolwarm',alpha=.18)
 ax.contour(xx,yy,z,levels=[-1,0,1],colors='black',linestyles=['--','-','--'],linewidths=[1,1.5,1])
 ax.scatter(*X.T,c=y,cmap='coolwarm',s=14,edgecolors='k',linewidths=.2)
 sv=model.support_vectors_;ax.scatter(*sv.T,s=55,facecolors='none',edgecolors='black',linewidths=.6)
 ax.set(title=title,xlabel='x1',ylabel='x2')
def task1():
 G=np.array([[2.,1.],[1.,1.],[-1.,0.],[0.,-1.]])
 h=np.array([6.,4.,0.,0.]);profit=np.array([3.,2.])
 sol=solvers.lp(matrix(-profit),matrix(G),matrix(h));x=np.array(sol['x']).ravel()
 verts=[]
 for i,j in combinations(range(len(h)),2):
  if abs(np.linalg.det(G[[i,j]]))<1e-12:continue
  q=np.linalg.solve(G[[i,j]],h[[i,j]])
  if np.all(G@q<=h+1e-9) and not any(np.allclose(q,v) for v in verts):verts.append(q)
 tab=pd.DataFrame(verts,columns=['tables','chairs']);tab['profit']=np.array(verts)@profit;save('lp_vertices',tab)
 print('LP optimum',x,'profit',profit@x);assert np.allclose(x,[2,2],atol=1e-5)
 edge=solvers.lp(matrix(-np.array([2.,1.])),matrix(G),matrix(h));print('Оптимальное ребро 2x1+x2=6:',np.array(edge['x']).ravel())
 xx,yy=np.meshgrid(np.linspace(0,4,180),np.linspace(0,5,180));feas=(2*xx+yy<=6)&(xx+yy<=4)
 fig,ax=plt.subplots(figsize=(6,5));ax.contourf(xx,yy,feas,levels=[.5,1.5],colors=['lightgray']);ax.contour(xx,yy,3*xx+2*yy,levels=np.arange(0,15,2),colors='blue',linestyles='--');ax.scatter(*np.array(verts).T,c='black');ax.scatter(*x,c='red',marker='*',s=150);ax.set(xlabel='Столы',ylabel='Стулья',title='Мебельная мастерская: допустимая область и прибыль');plt.show()
 P=np.diag([2.,8.]);q=np.array([-8.,-16.]);G=np.array([[1.,1.],[-1.,0.],[1.,0.],[0.,-1.]]);h=np.array([5.,0.,3.,0.])
 sol=solvers.qp(matrix(P),matrix(q),matrix(G),matrix(h),options={'show_progress':False,'abstol':1e-12,'reltol':1e-12,'feastol':1e-10});x=np.array(sol['x']).ravel();slack=h-G@x
 print('Без ограничений:',np.linalg.solve(P,-q),'с ограничениями:',x,'f=',sol['primal objective']);print('Slacks:',slack)
 assert np.allclose(x,[3.,2.],atol=1e-4)
 reduced=solvers.qp(matrix(P),matrix(q),matrix(G[[0,2]]),matrix(h[[0,2]]));assert np.allclose(x,np.array(reduced['x']).ravel(),atol=2e-4)
 removal=[]
 for drop in range(len(h)):
  keep=[i for i in range(len(h)) if i!=drop]
  ss=solvers.qp(matrix(P),matrix(q),matrix(G[keep]),matrix(h[keep]),options={'show_progress':False,'abstol':1e-12,'reltol':1e-12,'feastol':1e-10})
  xr=np.array(ss['x']).ravel();removal.append([drop,*xr,ss['primal objective']])
 save('qp_constraint_removal',pd.DataFrame(removal,columns=['removed_constraint','x1','x2','objective']))
 xx,yy=np.meshgrid(np.linspace(-.5,5,180),np.linspace(-.5,4,180));f=xx**2+4*yy**2-8*xx-16*yy;ok=(xx+yy<=5)&(xx>=0)&(xx<=3)&(yy>=0)
 fig,ax=plt.subplots(figsize=(6,5));ax.contour(xx,yy,f,levels=25);ax.contourf(xx,yy,ok,levels=[.5,1.5],colors=['gray'],alpha=.3);ax.scatter(*x,c='red',marker='*',s=130);ax.set(xlabel='x1',ylabel='x2',title='QP: линии уровня и ограниченный минимум');plt.show()
 return tab

def samples():
 return {'linear':make_blobs(n_samples=200,centers=[(-2,2),(2,-2)],random_state=1),
 'moons':make_moons(n_samples=200,noise=.1,random_state=1),
 'overlap':make_classification(n_samples=200,n_features=2,n_redundant=0,n_clusters_per_class=1,flip_y=.15,random_state=1)}
def quadratic(X):return np.column_stack([X,X[:,0]**2,X[:,0]*X[:,1],X[:,1]**2])
def task2():
 rows=[];fig,axes=plt.subplots(3,3,figsize=(14,12))
 for i,(name,(X,y)) in enumerate(samples().items()):
  for j,C in enumerate([.01,1.,100.]):
   model=LinearSVM(C=C).fit(X,y);boundary(axes[i,j],model,X,y,f'{name}, C={C}')
   rows.append([name,C,accuracy_score(2*y-1,model.predict(X)),len(model.support_),2/np.linalg.norm(model.weights_),model.primal_violation_])
 plt.tight_layout();plt.show();df=pd.DataFrame(rows,columns=['dataset','C','train_accuracy','n_support','margin','primal_violation']);save('linear',df)
 X,y=make_circles_data();model=LinearSVM(C=10.,transform=quadratic).fit(X,y)
 fig,ax=plt.subplots(figsize=(6,5));boundary(ax,model,X,y,'Явное квадратичное преобразование: кольца');plt.show();print('Quadratic accuracy',accuracy_score(2*y-1,model.predict(X)))
 return df

def make_circles_data():
 from sklearn.datasets import make_circles
 return make_circles(n_samples=200,factor=.4,noise=.08,random_state=1)
def task3():
 rows=[];kernels=[('linear',linear_kernel),('poly2',partial(poly_kernel,p=2)),('rbf',partial(rbf_kernel,gamma=1.))]
 fig,axes=plt.subplots(3,3,figsize=(14,12))
 for i,(name,(X,y)) in enumerate(samples().items()):
  a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
  for j,(kn,kernel) in enumerate(kernels):
   m=DualSVM(C=1.,kernel=kernel).fit(a,c);boundary(axes[i,j],m,b,d,f'{name}, {kn}')
   rows.append([name,kn,accuracy_score(2*c-1,m.predict(a)),accuracy_score(2*d-1,m.predict(b)),len(m.support_)])
 plt.tight_layout();plt.show();df=pd.DataFrame(rows,columns=['dataset','kernel','train','test','n_support']);save('kernels',df)
 X,y=samples()['moons'];a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
 rows=[];fig,axes=plt.subplots(3,3,figsize=(14,12))
 for i,p in enumerate([2,3,5]):
  for j,C in enumerate([.01,1.,100.]):
   m=DualSVM(C=C,kernel=partial(poly_kernel,p=p)).fit(a,c);boundary(axes[i,j],m,b,d,f'p={p}, C={C}')
   rows.append([p,C,accuracy_score(2*c-1,m.predict(a)),accuracy_score(2*d-1,m.predict(b))])
 plt.tight_layout();plt.show();save('poly_grid',pd.DataFrame(rows,columns=['p','C','train','test']))
 C_grid=[.01,1.,100.];g_grid=[.01,1.,100.];rows=[];fig,axes=plt.subplots(1,3,figsize=(15,4))
 for ax,(name,(X,y)) in zip(axes,samples().items()):
  a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y);scores=np.zeros((3,3))
  for i,C in enumerate(C_grid):
   for j,gamma in enumerate(g_grid):
    m=DualSVM(C=C,kernel=partial(rbf_kernel,gamma=gamma)).fit(a,c);scores[i,j]=accuracy_score(2*d-1,m.predict(b))
    rows.append([name,C,gamma,accuracy_score(2*c-1,m.predict(a)),scores[i,j]])
  sns.heatmap(scores,annot=True,fmt='.3f',xticklabels=g_grid,yticklabels=C_grid,ax=ax);ax.set(title=name,xlabel='gamma',ylabel='C')
 plt.tight_layout();plt.show();save('rbf_grid',pd.DataFrame(rows,columns=['dataset','C','gamma','train','test']))
 return df

def heart():
 columns=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']
 df=pd.read_csv('heart.csv',names=columns,na_values='?');display(df.head());print('shape',df.shape);df.info();display(df.describe());display(df.isna().sum());display(df.num.value_counts())
 clean=df.dropna().copy();print('Удалено строк:',len(df)-len(clean),'доля:',1-len(clean)/len(df))
 y=(clean.num>0).astype(int).to_numpy()*2-1
 X=pd.get_dummies(clean.drop(columns='num'),columns=['cp','restecg','slope','thal'],dtype=float);display(X.head());print('После подготовки:',X.shape)
 a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42);sc=StandardScaler().fit(a);aa=sc.transform(a);bb=sc.transform(b)
 C_grid=10.**np.arange(-3,6);rows=[];models=[]
 for C in C_grid:
  t=perf_counter();m=LinearSVM(C=C).fit(aa,c);models.append(m)
  rows.append([C,accuracy_score(c,m.predict(aa)),accuracy_score(d,m.predict(bb)),len(m.support_)/len(c),perf_counter()-t,m.solver_tolerance_,m.primal_violation_])
 linear=pd.DataFrame(rows,columns=['C','train','test','support_fraction','seconds','solver_tolerance','primal_violation']);save('heart_linear',linear)
 fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].plot(np.log10(C_grid),linear.train,'o-',label='train');axes[0].plot(np.log10(C_grid),linear.test,'o-',label='test');axes[0].set(xlabel='log10 C',ylabel='Accuracy');axes[0].legend();axes[1].plot(np.log10(C_grid),linear.support_fraction,'o-');axes[1].set(xlabel='log10 C',ylabel='Доля опорных векторов');plt.tight_layout();plt.show()
 best_i=int(linear.test.to_numpy().argmax());best=models[best_i];best_C=C_grid[best_i]
 gs=10.**np.arange(-3,3);cs=10.**np.arange(-3,6);scores=np.zeros((len(cs),len(gs)));rows=[];best_dual=None;best_score=-1
 for i,C in enumerate(cs):
  for j,g in enumerate(gs):
   m=DualSVM(C=C,kernel=partial(rbf_kernel,gamma=g)).fit(aa,c);test=accuracy_score(d,m.predict(bb));scores[i,j]=test
   rows.append([C,g,accuracy_score(c,m.predict(aa)),test,len(m.support_)/len(c)])
   if test>best_score:best_score=test;best_dual=m;best_params=(C,g)
 rbf=pd.DataFrame(rows,columns=['C','gamma','train','test','support_fraction']);save('heart_rbf',rbf)
 plt.figure(figsize=(10,6));sns.heatmap(scores,annot=True,fmt='.3f',xticklabels=gs,yticklabels=cs);plt.xlabel('gamma');plt.ylabel('C');plt.title('Heart: test accuracy RBF-SVM');plt.show()
 comparisons=[]
 for name,m,ref in [('linear',best,SVC(C=best_C,kernel='linear',tol=1e-7)),('rbf',best_dual,SVC(C=best_params[0],gamma=best_params[1],kernel='rbf',tol=1e-7))]:
  ref.fit(aa,c);pred=m.predict(bb);comparisons.append([name,accuracy_score(d,pred),accuracy_score(d,ref.predict(bb)),np.mean(pred==ref.predict(bb))])
 comparison=pd.DataFrame(comparisons,columns=['kernel','own','sklearn','prediction_agreement']);save('heart_comparison',comparison)
 raw=[]
 for C in C_grid:
  m=LinearSVM(C=C).fit(a.to_numpy(),c);raw.append([C,accuracy_score(c,m.predict(a.to_numpy())),accuracy_score(d,m.predict(b.to_numpy()))])
 raw=pd.DataFrame(raw,columns=['C','train','test']);save('heart_no_scaling',raw)
 raw_rbf=DualSVM(C=best_params[0],kernel=partial(rbf_kernel,gamma=best_params[1])).fit(a.to_numpy(),c)
 raw_rbf_score=accuracy_score(d,raw_rbf.predict(b.to_numpy()))
 save('heart_no_scaling_rbf',pd.DataFrame([{'C':best_params[0],'gamma':best_params[1],'scaled_test':best_score,'unscaled_test':raw_rbf_score}]))
 importance=pd.Series(np.abs(best.weights_),index=X.columns).sort_values(ascending=False);display(importance);importance.to_csv(OUT/'heart_weights.csv')
 fig,ax=plt.subplots(figsize=(8,6));importance.head(12).sort_values().plot.barh(ax=ax);ax.set(xlabel='|w| после стандартизации',title='Линейный SVM: наиболее весомые признаки');plt.tight_layout();plt.show()
 summary={'rows_before':len(df),'rows_after':len(clean),'features':len(X.columns),'best_linear_C':float(best_C),'linear_accuracy':float(linear.test.max()),'best_rbf_C':float(best_params[0]),'best_rbf_gamma':float(best_params[1]),'rbf_accuracy':float(best_score),'unscaled_best_accuracy':float(raw.test.max()),'unscaled_rbf_same_parameters_accuracy':float(raw_rbf_score),'top_features':importance.head(6).to_dict(),'support_fraction_best_linear':float(linear.iloc[best_i].support_fraction)}
 (OUT/'heart_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
 return summary
