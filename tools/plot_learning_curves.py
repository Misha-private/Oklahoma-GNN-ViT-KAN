#!/usr/bin/env python3
"""Plot actual training-history CSVs without extrapolation or fabricated epochs."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RUNS = [('A1','gnn_vit_direct_annette_final_v1','#465468'),
        ('A2','gnn_vit_kan_q_annette_final_v1','#0072B2'),
        ('A3','gnn_vit_kan_q_ps_annette_final_v1','#D55E00')]
PANELS = [('Temperature','val_rmse_t','RMSE (K)',1),
          ('Specific humidity','val_rmse_q',r'RMSE (g kg$^{-1}$)',1000),
          ('Zonal wind','val_rmse_u',r'RMSE (m s$^{-1}$)',1),
          ('Meridional wind','val_rmse_v',r'RMSE (m s$^{-1}$)',1),
          ('Surface pressure','val_rmse_ps','RMSE (Pa)',1),
          ('Combined validation loss','val_loss','Normalized MSE',1)]
FIELDS = ['epoch','train_loss','val_loss',*[p[1] for p in PANELS[:-1]]]


def read_history(path):
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS)-set(reader.fieldnames or [])
        if missing:raise ValueError(f'{path}: missing columns {sorted(missing)}')
        data = {k:[] for k in FIELDS}
        for row in reader:
            for k in FIELDS:data[k].append(float(row[k]))
    data = {k:np.asarray(v) for k,v in data.items()}
    e = data['epoch']
    if not len(e) or any(not np.isfinite(v).all() for v in data.values()):
        raise ValueError(f'{path}: empty or nonfinite history')
    if np.any(e != np.floor(e)) or np.any(e < 1) or np.any(np.diff(e) <= 0):
        raise ValueError(f'{path}: epochs must be increasing unique positive integers')
    if any(np.any(v < 0) for k,v in data.items() if k!='epoch'):
        raise ValueError(f'{path}: negative error/loss')
    return data


def selected(data,step):
    epochs=data['epoch']
    mask=np.ones(len(epochs),dtype=bool) if step==1 else (epochs%step==0)
    mask[-1]=True
    return mask


def save(fig,stem):
    for suffix in ['pdf','png']:fig.savefig(stem.with_suffix('.'+suffix),dpi=300)
    plt.close(fig)


def style(ax):
    ax.grid(axis='y',alpha=.22)
    ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--sample-step',type=int,default=1)
    a=p.parse_args()
    if a.sample_step<1:p.error('--sample-step must be positive')
    histories=[read_history(a.base/folder/'training_history.csv') for _,folder,_ in RUNS]
    a.output_dir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(12,6.5),sharex=True,layout='constrained')
    for ax,(title,key,units,scale) in zip(axes.flat,PANELS):
        for (name,_,color),data in zip(RUNS,histories):
            m=selected(data,a.sample_step)
            ax.plot(data['epoch'][m],data[key][m]*scale,label=f'{name} (last {int(data["epoch"][-1])})',color=color,lw=1.7,marker='o',ms=2.5)
        ax.set_title(title);ax.set_ylabel(units);style(ax)
    for ax in axes[-1]:ax.set_xlabel('Training epoch')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Validation RMSE and objective evolution')
    save(fig,a.output_dir/'validation_rmse')
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,layout='constrained')
    for ax,key,title in zip(axes,['train_loss','val_loss'],['Training objective','Validation objective']):
        for (name,_,color),data in zip(RUNS,histories):
            m=selected(data,a.sample_step)
            ax.plot(data['epoch'][m],data[key][m],label=name,color=color,lw=1.7,marker='o',ms=2.5)
        ax.set_title(title);ax.set_xlabel('Training epoch');ax.set_ylabel('Normalized five-variable MSE');style(ax)
    axes[0].legend()
    save(fig,a.output_dir/'cost_function')
    with (a.output_dir/'curve_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['model','last_epoch','best_epoch','minimum_validation_loss'])
        for (name,_,_),data in zip(RUNS,histories):
            i=int(np.argmin(data['val_loss']));writer.writerow([name,int(data['epoch'][-1]),int(data['epoch'][i]),float(data['val_loss'][i])])
    print('Saved curves and summary in',a.output_dir)


if __name__=='__main__':main()
