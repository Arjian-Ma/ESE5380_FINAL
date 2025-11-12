import pandas as pd

# 单个文件
df = pd.read_parquet("/home/luze/ESE5380_FINAL/Data/raw/xy_rows.parquet")            # 需要安装 pyarrow 或 fastparquet
df.to_csv("/home/luze/ESE5380_FINAL/Data/processed/xy_rows_full.csv", index=False)