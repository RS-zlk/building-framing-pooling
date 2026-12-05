from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
coverage=pd.read_csv(root/'coverage.csv').set_index('tile')
table=pd.read_parquet(root/'matched.parquet')
assert len(coverage)==114 and len(table)==3*coverage.matched.sum()
assert table.groupby(['tile','component']).size().eq(3).all()
for mode in ('center','contour'):
    table[mode]=table[mode].ge(.48).eq(table.label).astype(float)
values=table.groupby(['tile','component','label'])[['center','contour']].mean().reset_index()
rng=np.random.default_rng(20261129)
weights=rng.multinomial(len(coverage),np.full(len(coverage),1/len(coverage)),size=2000)
boot=[]
for label,group in values.groupby('label'):
    tiles=group.groupby('tile')[['center','contour']].sum().reindex(coverage.index,fill_value=0)
    counts=group.groupby('tile').size().reindex(coverage.index,fill_value=0)
    boot.append((weights@tiles.to_numpy())/(weights@counts.to_numpy())[:,None])
paired=np.mean(boot,axis=0)*100
print('tile bootstrap CI delta pp',np.percentile(paired[:,1]-paired[:,0],[2.5,97.5]));print('BA percent',values.groupby('label')[['center','contour']].mean().mean()*100);print('end to end damaged recall',values.loc[values.label==1,['center','contour']].sum()/coverage.damaged.sum());print('>=32 px',table.drop_duplicates(['tile','component']).error_224.ge(32).sum())
