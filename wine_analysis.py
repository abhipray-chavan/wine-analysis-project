import pandas as pd 

whitewine_filepath = 'data/winequality-white.csv'
redwine_filepath = 'data/winequality-red.csv'

df_red = pd.read_csv(redwine_filepath, sep=';')
df_white = pd.read_csv(whitewine_filepath, sep=';')

print(df_red.head())
print(df_white.head())
print(df_red.describe())
print(df_white.describe())
