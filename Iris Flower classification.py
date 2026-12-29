#!/usr/bin/env python
# coding: utf-8

# In[2]:


# IRIS FLOWER CLASSIFICATION


### Name: Aleti Vennela Ameksha


### Track: Data Science


### Internship: Oasis Infobyte


# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# In[4]:


from sklearn.datasets import load_iris


# In[5]:


iris = load_iris()


# In[6]:


df = pd.DataFrame(iris.data, columns=iris.feature_names)

df['species'] = iris.target


# In[7]:


df.head()


# In[8]:


df.shape



# In[9]:


df.info()


# In[10]:


df.isnull().sum()


# In[11]:


df.describe()


# In[12]:


df['species'].value_counts()


# In[13]:


df['species_name'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})


# In[14]:


df.head()


# In[15]:


sns.pairplot(df, hue='species_name')

plt.show()


# In[16]:


plt.figure(figsize=(8, 5))

sns.boxplot(x='species_name', y='petal length (cm)', data=df ,color = 'pink')

plt.title('Petal Length Distribution by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')

plt.show()


# In[17]:


plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x='petal length (cm)',
    y='petal width (cm)',
    hue='species_name'
)

plt.title('Petal Length vs Petal Width')
plt.show()


# In[18]:


X = df[iris.feature_names]

y = df['species']


# In[19]:


print("Features shape:", X.shape)
print("Target shape:", y.shape)


# In[20]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# In[21]:


print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# In[22]:


print("Training species distribution:")
print(y_train.value_counts())

print("\nTesting species distribution:")
print(y_test.value_counts())


# In[23]:


# LOGISTIC REGRESSION


# In[24]:


from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(max_iter=200)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

print("Logistic Regression model trained successfully!")


# In[25]:


# DECISION TREE CLASSIFIER


# In[26]:


from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

print("Decision Tree model trained successfully!")


# In[27]:


# KNN CLASSIFIER


# In[28]:


from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train, y_train)

knn_predictions = knn_model.predict(X_test)

print("KNN model trained successfully!")


# In[29]:


# RANDOM FOREST CLASSIFIER


# In[30]:


from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("Random Forest model trained successfully!")


# In[31]:


results = pd.DataFrame({
    'Actual': y_test.values,
    'Logistic Regression': lr_predictions,
    'Decision Tree': dt_predictions,
    'KNN': knn_predictions,
    'Random Forest': rf_predictions
})

results.head(10)


# In[32]:


from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# In[33]:


models = {
    'Logistic Regression': lr_predictions,
    'Decision Tree': dt_predictions,
    'KNN': knn_predictions,
    'Random Forest': rf_predictions
}

accuracy_results = {}

for model_name, predictions in models.items():
    accuracy = accuracy_score(y_test, predictions)
    accuracy_results[model_name] = accuracy

    print(f"{model_name}: {accuracy:.4f}")


# In[34]:


accuracy_df = pd.DataFrame(
    list(accuracy_results.items()),
    columns=['Algorithm', 'Accuracy']
)

accuracy_df = accuracy_df.sort_values(
    by='Accuracy',
    ascending=False
)

accuracy_df


# In[35]:


plt.figure(figsize=(9, 5))

sns.barplot(
    data=accuracy_df,
    x='Algorithm',
    y='Accuracy',
    color='violet'
)

plt.title('Accuracy Comparison of Classification Models')
plt.xlabel('Machine Learning Algorithms')
plt.ylabel('Accuracy')
plt.xticks(rotation=20)

plt.show()


# In[36]:


for model_name, predictions in models.items():

    print("\n", "=" * 50)
    print(model_name)
    print("=" * 50)

    print(classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    ))


# In[37]:


colors = ['Blues', 'Greens', 'Oranges', 'Purples']

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (model_name, predictions), color in zip(
    axes.flatten(), models.items(), colors
):

    cm = confusion_matrix(y_test, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap=color,
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
        linewidths=1,
        linecolor='white',
        ax=ax
    )

    ax.set_title(model_name, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.suptitle('Confusion Matrix Comparison', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.show()


# In[38]:


accuracy_df['Accuracy_Percentage'] = (
    accuracy_df['Accuracy'] * 100
).round(2)

accuracy_df


# In[39]:


plt.figure(figsize=(10, 5))

ax = sns.barplot(
    data=accuracy_df,
    x='Algorithm',
    y='Accuracy_Percentage',
    hue='Algorithm',
    palette=['#3498DB', '#2ECC71', '#F39C12', '#9B59B6'],
    legend=False
)

plt.title('Machine Learning Model Accuracy Comparison',
          fontsize=15, fontweight='bold')

plt.xlabel('Algorithms')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 110)

for container in ax.containers:
    ax.bar_label(container, fmt='%.2f%%', padding=3)

plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# In[40]:


best_model_name = accuracy_df.iloc[0]['Algorithm']
best_accuracy = accuracy_df.iloc[0]['Accuracy_Percentage']

print("Best Model:", best_model_name)
print("Best Accuracy:", best_accuracy, "%")


# In[41]:


from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

knn_scaled_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

knn_scaled_model.fit(X_train, y_train)

knn_scaled_predictions = knn_scaled_model.predict(X_test)

knn_scaled_accuracy = accuracy_score(
    y_test,
    knn_scaled_predictions
)

print("Scaled KNN Accuracy:", round(knn_scaled_accuracy * 100, 2), "%")


# In[42]:


# Predicting new Iris flower

new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=iris.feature_names
)

prediction = lr_model.predict(new_flower)

predicted_species = iris.target_names[prediction[0]]

print("Predicted Iris Species:", predicted_species)


# In[ ]:


### Conclusion

#In this project, I developed a Machine Learning classification system to predict Iris flower species using four features: sepal length, sepal width,
#petal length, and petal width.
#I trained and evaluated four classification algorithms:

#1. Logistic Regression
#2. Decision Tree
#3. K-Nearest Neighbors (KNN)
#4. Random Forest

#The models were evaluated using accuracy score, confusion matrix, precision, recall, and F1-score.
#Logistic Regression achieved the highest test accuracy of **100%** on the 20% test split.
#I also implemented feature scaling for KNN and tested the trained model using new flower measurements.

#This project helped me understand data preprocessing, exploratory data analysis, data visualization, classification algorithms, and model evaluation
#using Python and Scikit-learn.

