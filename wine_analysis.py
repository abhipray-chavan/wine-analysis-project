import pandas as pd 

#importing the dataset
whitewine_filepath = 'data/winequality-white.csv'
redwine_filepath = 'data/winequality-red.csv'

df_red = pd.read_csv(redwine_filepath, sep=';')
df_white = pd.read_csv(whitewine_filepath, sep=';')

# print(df_red.head())
# print(df_white.head())
# print(df_red.describe())
# print(df_white.describe())

#data cleaning and preparation
df_red['wine_type'] = 'red'
df_white['wine_type'] = 'white'

df = pd.concat([df_red, df_white], ignore_index=True)
# print(df.sample(5))
# print(df.info())

duplicate_rows = df.duplicated()
# print(duplicate_rows.sum())

df = df.drop_duplicates()


