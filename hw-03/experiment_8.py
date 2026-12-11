"""Full LIBSVM GD/Newton comparison. Uses exact dense Hessians, never a surrogate."""
from pathlib import Path
import gc,time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_svmlight_file
from optimization import gradient_descent,newton
from oracles import LogRegL2Oracle

def run(data_dir='data',output_dir='results'):
 out=Path(output_dir);out.mkdir(exist_ok=True);records=[]
 paths={'w8a':'w8a','gisette':'gisette_scale.bz2','real-sim':'real-sim.bz2'}
 for name,filename in paths.items():
  print('LOAD',name,flush=True)
  A,b=load_svmlight_file(str(Path(data_dir)/filename));b=np.where(b>0,1.,-1.)
  m,n=A.shape;oracle=LogRegL2Oracle(A,b,1/m);x0=np.zeros(n)
  fig,axes=plt.subplots(1,2,figsize=(12,4))
  for method in [gradient_descent,newton]:
   print('RUN',name,method.__name__,A.shape,'Hessian GiB',n*n*8/2**30,flush=True)
   start=time.perf_counter();x,msg,h=method(oracle,x0,trace=True)
   elapsed=time.perf_counter()-start
   t=np.asarray(h['time']);g=np.asarray(h['grad_norm']);f=np.asarray(h['func']).ravel()
   axes[0].plot(t,f,label=method.__name__,linewidth=2)
   axes[1].semilogy(t,np.maximum(g*g/(g[0]*g[0]),np.finfo(float).tiny),label=method.__name__,linewidth=2)
   np.savez_compressed(out/f'{name}_{method.__name__}.npz',time=t,func=f,grad_norm=g,x_star=x)
   row={'dataset':name,'file':filename,'m':m,'n':n,'nnz':A.nnz,'lambda':1/m,'method':method.__name__,'status':msg,'iterations':len(t)-1,'seconds':elapsed,'final_f':float(f[-1]),'relative_gradient_squared':float((g[-1]/g[0])**2),'dense_hessian_GiB':n*n*8/2**30}
   records.append(row);pd.DataFrame(records).to_csv(out/'optimization_results.csv',index=False)
   print('DONE',row,flush=True);gc.collect()
  for ax,ylabel in zip(axes,['Значение функции','Относительный квадрат нормы градиента']):
   ax.set(xlabel='Время работы, с',ylabel=ylabel);ax.legend();ax.grid(alpha=.3)
  fig.suptitle(name);fig.tight_layout();fig.savefig(out/f'{name}_convergence.png',dpi=150);plt.close(fig)
  del A,oracle;gc.collect()
 return pd.DataFrame(records)
if __name__=='__main__':
 from threadpoolctl import threadpool_limits
 threadpool_limits(limits=3)
 run()
