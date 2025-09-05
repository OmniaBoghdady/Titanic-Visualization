# Titanic Visualization Assignment

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic dataset (Seaborn has a built-in version)
df = sns.load_dataset('titanic')

# Basic info
print(df.head())
print(df.info())

# Set a nice style
sns.set(style="whitegrid")

# 2. Bar Plot: Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x='survived', data=df, palette='coolwarm')
plt.title('Survival Count')
plt.show()

# 3. Count Plot: Passenger Class
plt.figure(figsize=(6,4))
sns.countplot(x='pclass', data=df, hue='survived', palette='muted')
plt.title('Passenger Class vs Survival')
plt.show()

# 4. Histogram: Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(df['age'].dropna(), kde=True, bins=30)
plt.title('Age Distribution')
plt.show()

# 5. Box Plot: Age vs Passenger Class
plt.figure(figsize=(6,4))
sns.boxplot(x='pclass', y='age', data=df, palette='Set2')
plt.title('Age by Passenger Class')
plt.show()

# 6. Pie Chart: Embarked
plt.figure(figsize=(6,6))
df['embarked'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, colors=['lightblue','lightgreen','orange'])
plt.title('Port of Embarkation')
plt.ylabel('')
plt.show()

# 7. Heatmap: Correlation
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
