"""Primal and dual soft-margin SVM solved directly by CVXOPT QP."""
import numpy as np
from cvxopt import matrix, solvers
from sklearn.base import BaseEstimator, ClassifierMixin
solvers.options.update(show_progress=False,abstol=1e-8,reltol=1e-8,feastol=1e-8,maxiters=200)
def linear_kernel(X1,X2):return X1@X2.T
def poly_kernel(X1,X2,p=2):return (X1@X2.T+1.)**p
def rbf_kernel(X1,X2,gamma=1.):
 d=np.sum(X1**2,axis=1)[:,None]+np.sum(X2**2,axis=1)[None,:]-2*X1@X2.T
 return np.exp(-gamma*np.maximum(d,0))
def labels(y):
 y=np.asarray(y,dtype=float).ravel()
 if set(np.unique(y))=={0.,1.}:y=2*y-1
 if set(np.unique(y))!={-1.,1.}:raise ValueError('Two classes ±1 are required')
 return y
class LinearSVM(ClassifierMixin,BaseEstimator):
 def __init__(self,C=1.,transform=None):self.C=C;self.transform=transform
 def fit(self,X,y):
  original=np.asarray(X,dtype=float);X=original if self.transform is None else self.transform(original);y=labels(y)
  if self.C<=0:raise ValueError('C must be positive')
  n,d=X.shape
  P=np.diag(np.r_[np.ones(d),np.zeros(n+1)])
  q=np.r_[np.zeros(d+1),np.full(n,self.C)]
  G=np.vstack([np.column_stack([-y[:,None]*X,-y,-np.eye(n)]),np.column_stack([np.zeros((n,d+1)),-np.eye(n)])])
  h=np.r_[-np.ones(n),np.zeros(n)]
  scale=max(1.,float(self.C))
  sol=solvers.qp(matrix(P/scale),matrix(q/scale),matrix(G),matrix(h))
  self.solver_tolerance_=1e-8
  if sol['status']!='optimal':
   # Positive objective rescaling preserves the primal minimizer. An explicit
   # 1e-5 numerical tolerance is used only if the stricter QP stagnates.
   sol=solvers.qp(matrix(P/scale),matrix(q/scale),matrix(G),matrix(h),options={'show_progress':False,'abstol':1e-5,'reltol':1e-5,'feastol':1e-5,'maxiters':300,'refinement':2})
   self.solver_tolerance_=1e-5
  self.solver_status_=sol['status']
  if sol['status']!='optimal':raise RuntimeError(f'Primal QP: C={self.C}, status={sol["status"]}, gap={sol["gap"]}, primal={sol["primal infeasibility"]}, dual={sol["dual infeasibility"]}')
  z=np.asarray(sol['x']).ravel();self.weights_=z[:d];self.bias_=float(z[d]);self.slack_=z[d+1:]
  self.alpha_=scale*np.asarray(sol['z']).ravel()[:n];self.support_=np.flatnonzero(y*(X@self.weights_+self.bias_)<=1.+1e-4)
  self.support_vectors_=original[self.support_];self.classes_=np.array([-1.,1.])
  self.primal_violation_=float(max(0.,np.max(G@z-h)))
  self.complementarity_=float(np.max(np.abs(np.asarray(sol['z']).ravel()*(h-G@z))))
  return self
 def decision_function(self,X):
  X=np.asarray(X,dtype=float);X=X if self.transform is None else self.transform(X)
  return X@self.weights_+self.bias_
 def predict(self,X):return np.where(self.decision_function(X)>=0,1.,-1.)
class DualSVM(ClassifierMixin,BaseEstimator):
 def __init__(self,C=1.,kernel=None):self.C=C;self.kernel=kernel
 def fit(self,X,y):
  self.X_=np.asarray(X,dtype=float);self.y_=labels(y);n=len(y)
  if self.C<=0:raise ValueError('C must be positive')
  kernel=linear_kernel if self.kernel is None else self.kernel
  K=kernel(self.X_,self.X_);P=K*np.outer(self.y_,self.y_);P=(P+P.T)/2
  options={'show_progress':False,'abstol':1e-10,'reltol':1e-12,'feastol':1e-9,'maxiters':300,'refinement':2} if self.C>=1e4 else dict(solvers.options)
  sol=solvers.qp(matrix(P),matrix(-np.ones(n)),matrix(np.vstack([-np.eye(n),np.eye(n)])),matrix(np.r_[np.zeros(n),np.full(n,self.C)]),matrix(self.y_[None,:]),matrix(0.),options=options)
  self.solver_status_=sol['status']
  if sol['status']!='optimal':raise RuntimeError('Dual QP: '+sol['status'])
  self.alpha_=np.asarray(sol['x']).ravel();tol=min(1e-5,self.C*1e-4)
  lower=self.alpha_<=tol;upper=self.alpha_>=self.C-tol;free=~(lower|upper)
  residual=self.y_-K@(self.alpha_*self.y_)
  if free.any():self.bias_=float(residual[free].mean())
  else:
   # KKT: y=+1, alpha=0 or y=-1, alpha=C => b >= y-g; reversed => b <= y-g.
   low=((self.y_==1)&lower)|((self.y_==-1)&upper)
   high=((self.y_==-1)&lower)|((self.y_==1)&upper)
   lo=float(residual[low].max()) if low.any() else -np.inf
   hi=float(residual[high].min()) if high.any() else np.inf
   if not np.isfinite(lo) or not np.isfinite(hi):raise RuntimeError('Unbounded KKT bias interval')
   self.bias_=float((lo+hi)/2)
  self.support_=np.flatnonzero(~lower);self.support_vectors_=self.X_[self.support_];self.classes_=np.array([-1.,1.])
  self.equality_residual_=float(abs(self.alpha_@self.y_))
  self.box_violation_=float(max(0.,-self.alpha_.min(),self.alpha_.max()-self.C))
  return self
 def decision_function(self,X):
  X=np.asarray(X,dtype=float);kernel=linear_kernel if self.kernel is None else self.kernel
  return np.concatenate([kernel(X[i:i+1024],self.X_)@(self.alpha_*self.y_)+self.bias_ for i in range(0,len(X),1024)])
 def predict(self,X):return np.where(self.decision_function(X)>=0,1.,-1.)
