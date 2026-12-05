from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
geometry = pd.read_parquet(root/'morphology.parquet')
geometry['state'] = geometry.operation.map({'erosion':'erode_k','dilation':'dilate_k'}) + geometry.steps.astype(str)
geometry['same'] = (geometry.interior_replaced+geometry.context_replaced).eq(0)
raw = pd.read_parquet('outputs/matched_support_v1/robustness_inference_v1/robustness_predictions.parquet',filters=[('experiment','=','R1_footprint_error')])
keys = ['cohort','building_id','target_city_fold','seed']
reference = raw.loc[raw.state.eq('clean'),keys+['probability_damaged','prediction_2class']]
tested = raw[raw.state.isin(geometry.state.unique())].merge(reference,on=keys,suffixes=('','_clean'),validate='many_to_one')
tested = tested.merge(geometry,on=['cohort','building_id','state'],validate='many_to_one')
assert len(tested)==45696*4
tested['delta'] = (tested.probability_damaged-tested.probability_damaged_clean).abs()
tested['flip'] = tested.prediction_2class.ne(tested.prediction_2class_clean)
summary=tested.groupby([tested.cohort.str.split('/').str[0],'state','same']).agg(rows=('delta','size'),max_abs_dp=('delta','max'),mean_abs_dp=('delta','mean'),flip_rate=('flip','mean'))
summary.to_csv(root/'morph_prediction_summary.csv')
print(summary.round(4).to_string())
