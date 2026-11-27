import numpy as np
import pandas as pd

df = pd.read_csv("D:/Assignments/Data Science/Final_data.csv")

df.columns = [col.strip().replace("\n", " ") for col in df.columns]


for col in df.select_dtypes(include="object").columns:
  df[col] = (
      df[col]
      .astype(str)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
      .replace({"": np.nan, "nan": np.nan, "None": np.nan})
  )

df = df.dropna(how="all").drop_duplicates()

df.to_csv("Final_data_2_cleaned.csv", index=False)
print("Done! Cleaned shape:", df.shape)