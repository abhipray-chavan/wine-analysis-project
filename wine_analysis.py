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
# numeric_columns = df.select_dtypes(include=['number'])

#creating a correlation heatmap 
# plt.figure(figsize=(10, 6))
# sns.heatmap(numeric_columns.corr(), annot=True, cmap='coolwarm')
# plt.title('Correlation Heatmap')
# plt.show()

df['quality_label'] = df['quality'].apply(lambda x: 'good' if x >=7 else 'bad')
# print(df['quality_label'].value_counts)

# preparing data for the model 
X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

# applying one hot encoding to non numeric datatypes 
X = pd.get_dummies(X, columns=['wine_type'])

# model 
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# model = DecisionTreeClassifier(random_state=42)
# model.fit(X_train, y_train)

# y_pred = model.predict(X_test)

# print('Accuracy: ', accuracy_score(y_test, y_pred))
# print('Classification Report: ', classification_report(y_test, y_pred))
# print('Confusion Matrix: ', confusion_matrix(y_test, y_pred))

# sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='coolwarm')
# plt.title('Confusion Matrix')
# plt.show()

# using class weight to handle the imbalance 

# balanced_model = DecisionTreeClassifier(class_weight='balanced', random_state=42)
# balanced_model.fit(X_train, y_train)

# y_pred = balanced_model.predict(X_test)

# print('Accuracy: ', accuracy_score(y_test, y_pred))
# print('Classification Report: ', classification_report(y_test, y_pred))
# print('Confusion Matrix: ', confusion_matrix(y_test, y_pred))

# sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='coolwarm')
# plt.title('Confusion Matrix')
# plt.show()

# using RandomForest for improved scores 
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

print('Accuracy: ', accuracy_score(y_test, y_pred))
print('Classification Report: ', classification_report(y_test, y_pred))
print('Confusion Matrix: ', confusion_matrix(y_test, y_pred))
