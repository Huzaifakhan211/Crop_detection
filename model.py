import pickle
import pandas as pd
import pickle  #  Required to save the model

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv(r'C:\Users\KLH\Desktop\crop detection\templates\Crop_recommendation.csv')

# Split features and labels
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save the model using pickle
pickle.dump(model, open("model.pkl", "wb"))
