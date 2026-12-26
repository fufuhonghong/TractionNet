"""Make fold-specific dataset force baselines from training cells only.

For each fold and imaging dataset, compute the mean spatial force magnitude per
frame and then average over the training cells in that fold. The resulting CSV
keeps the data.py baseline schema but contains one fold-specific value per cell.
"""
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from mp.train import folds

def cell_force_mean(root, cell):
    vals=[]
    for f in sorted(glob.glob(os.path.join(root, cell, 'frame_*.npy'))):
        a=np.load(f, mmap_mode='r')
        fx=np.asarray(a[0], dtype=np.float32); fy=np.asarray(a[1], dtype=np.float32)
        vals.append(np.hypot(fx, fy).mean())
    if not vals: raise RuntimeError(f'no frames for {cell}')
    return float(np.mean(vals))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True); ap.add_argument('--out',required=True); ap.add_argument('--n-folds',type=int,default=3); ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args(); root=Path(a.root); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(root/'cell_force_baselines_bydataset.csv')
    cells=sorted([p.name for p in root.iterdir() if p.is_dir()]); fmap=folds(cells,a.n_folds,a.seed)
    cache={}
    for c in cells:
        print('cell',c,flush=True); cache[c]=cell_force_mean(root,c)
    datasets=base.set_index('cell').dataset.to_dict()
    for fold in range(a.n_folds):
        train=[c for c in cells if fmap[c]!=fold]
        means={}
        for ds in sorted(set(datasets.values())):
            vals=[cache[c] for c in train if datasets[c]==ds]
            if not vals: raise RuntimeError(f'no train cells for {ds}, fold {fold}')
            means[ds]=float(np.mean(vals))
        outdf=base.copy(); outdf['F_lifetime_mean_avg']=[means[datasets[c]] for c in outdf.cell]
        outdf['fold']=fold; outdf['normalization_source']='training_cells_only'; outdf.to_csv(out/f'force_baselines_fold{fold}.csv',index=False)
        print('fold',fold,'train_cells',len(train),'means',means,flush=True)
if __name__=='__main__': main()
