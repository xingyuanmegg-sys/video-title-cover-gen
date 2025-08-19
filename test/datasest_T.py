import pandas as pd

df= pd.read_csv('../datasets/USvideos.csv')

print(df.columns)

print(df.head(1)['description'])

# 读取CSV文件
dm = pd.read_csv('../data_used/useful_id_title.csv')

# 去除重复行（保留第一个出现的）
dm_unique = dm.drop_duplicates()

# 保存到新文件
dm_unique.to_csv('output.csv', index=False)