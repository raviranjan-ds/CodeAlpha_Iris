# import required Libraries

import pandas as pd
import numpy as np

# Import Iris dataset loader

from sklearn.datasets import load_iris

# Import function to split dataset into training and testing

from sklearn.neighbors import KNeighborsClassifier

# Import accuracy and classification report metrics

from sklearn.metrics import accuracy_score, classification_report

# Import visualization libraries 

import matplotlib.pyplot as plt
import seaborn as sns

# Load the Iris dataset

iris = load_iris()

# Convert dataset into a DataFrame

df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

# Add target column (species)

df['species'] = iris.target

# Display first 5 rows of dataset

df.head()

# Display dataset information

df.info()

# Display statistical summary
df.describe()

# Check for missing values
df.isnull().sum()

# Visualize relationships between features
sns.pairplot(df, hue='species')

# Display the plot
plt.show()

# split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Make predictions on test data
y_pred = model.predict(X_test)

# Display predicted values
print(y_pred)

# Calculate accuracy of the model

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Display detailed classification report
print(classification_report(y_test, y_pred))

# Import confusion matrix
from sklearn.metrics import confusion_matrix

# Create confusiion matrix
cm = confusion_matrix(y_test, y_pred)

# Visualize confusion matrix using heatmap
sns.heatmap(cm, annot=True)

plt.xlabel("Predicted")
plt.ylabel("Actual")

# Display the plot
plt.show()