import pandas as pd

df = pd.read_csv('../datasets/USvideos.csv')
df_sample = df.head(100)
sample_csv_path = '../data_used/sampled_10_videos.csv'
df_sample.to_csv(sample_csv_path, index=False)
print('已保存采样数据到', sample_csv_path)