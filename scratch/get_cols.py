import pandas as pd
df = pd.read_csv('C:/Users/malig/.gemini/antigravity/scratch/network-intrusion-detection/data/nf_unsw_nb15_v2/NF-UNSW-NB15-v2.csv', nrows=1)
drop_cols = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'Label', 'Attack']
cols = [c for c in df.columns if c not in drop_cols]
print(repr(cols))
