import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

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

#exploratory data analysis 
sns.set_style('dark')
# print(df.groupby('wine_type').describe())

# a countplot for the quality column
# plt.figure(figsize=(10, 6))
# sns.countplot(x='quality', hue='wine_type', data=df, palette={'red': 'red', 'white': 'white'})
# plt.title('Wine Quality Distribution by Type')
# plt.xlabel('Quality')
# plt.ylabel('Count')
# plt.legend(title = 'Wine Type')
# plt.show()

# a boxplot for the alcohol column
# plt.figure(figsize=(10, 6))
# sns.boxplot(x='wine_type', y='alcohol', data=df, palette={'red': 'red', 'white': 'white'})
# plt.title('Alcohol Content by Wine Type')
# plt.xlabel('Wine Type')
# plt.ylabel('Alcohol Content (%)')
# plt.show()

# a boxplot for the citric acid column 
# plt.figure(figsize=(10, 6))
# sns.boxplot(x='wine_type', y='citric acid', data=df, palette={'red': 'red', 'white': 'white'})
# plt.title('Citric Acid Content by Wine Type')
# plt.xlabel('Wine Type')
# plt.ylabel('Citric Acid Content (%)')
# plt.show()

#selecting only the numeric columns
numeric_columns = df.select_dtypes(include=['number'])

#creating a correlation heatmap 
plt.figure(figsize=(10, 6))
sns.heatmap(numeric_columns.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()