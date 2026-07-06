#1. Check if any null values are present in the dataset
#2. Handle missing values if any
#3. Print all the statistical measures of numerical features
#4. Create a count plot for all the Categorical variables
#5. Create a pie chart for features Race/Ethnicity and Parental Level of Education
#6. How many males and females are there belonging from different race groups?
#7. How many male and female students have opted for different types of lunch?
#8. Check distribution and skewness of Quantitative features
#9. Are features Gender and Math Score associated?
#10. Create a heatmap to check the correlation between features

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#1. Check if any null values are present in the dataset
data = pd.read_csv('StudentsPerformance.csv')
print("Null values in the dataset:\n", data.isnull().sum())
#2. Handle missing values if any
# In this case, we will drop rows with missing values
data.dropna(inplace=True)
#3. Print all the statistical measures of numerical features
print("\nStatistical measures of numerical features:\n", data.describe())
#4. Create a count plot for all the Categorical variables
categorical_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
for feature in categorical_features:
    plt.figure(figsize=(8, 5))
    sns.countplot(x=feature, data=data)
    plt.title(f'Count Plot of {feature}')
    plt.xticks(rotation=45)
    plt.show()
#5. Create a pie chart for features Race/Ethnicity and Parental Level of Education
plt.figure(figsize=(8, 5))
# Pie chart for Race/Ethnicity and Parental Level of Education
plt.subplot(1, 2, 1)
data['race/ethnicity'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90)
plt.title('Race/Ethnicity Distribution')
plt.subplot(1, 2, 2)
data['parental level of education'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90)
plt.title('Parental Level of Education Distribution')
plt.tight_layout()
plt.show()
#6. How many males and females are there belonging from different race groups?
male_female_race_counts = data.groupby(['gender', 'race/ethnicity']).size().unstack()
print("\nNumber of males and females belonging to different race groups:\n",    male_female_race_counts)
#7. How many male and female students have opted for different types of lunch?
lunch_counts = data.groupby(['gender', 'lunch']).size().unstack()
print("\nNumber of male and female students who have opted for different types of lunch:\n", lunch_counts)
#8. Check distribution and skewness of Quantitative features 
quantitative_features = ['math score', 'reading score', 'writing score']
for feature in quantitative_features:
    plt.figure(figsize=(8, 5))
    sns.histplot(data[feature], kde=True)
    plt.title(f'Distribution of {feature}')
    plt.xlabel(feature)
    plt.ylabel('Frequency')
    plt.show()
    skewness = data[feature].skew()
    print(f'Skewness of {feature}: {skewness}')
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=data[feature])
    plt.title(f'Boxplot of {feature}')
    plt.show()
#9. Are features Gender and Math Score associated?
plt.figure(figsize=(8, 5))
sns.boxplot(x='gender', y='math score', data=data)
plt.title('Boxplot of Math Score by Gender')
plt.show()
#10. Create a heatmap to check the correlation between features
correlation_matrix = data.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()
