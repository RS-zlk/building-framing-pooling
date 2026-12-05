"""提取原 extent 几何，stdout 写出 tile、实例 ID 与裁剪范围。"""
import pandas as pd
import sys
p='/path/to/project/code/outputs/r2_valid_percentiles_20261201/geometry.csv'
a=pd.read_csv(p);a[a.kind.eq('ref')][['tile','id','raw_geom']].to_csv(sys.stdout,index=False)
