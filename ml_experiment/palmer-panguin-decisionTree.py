import pandas as pd
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import precision_score
from sklearn.metrics import roc_auc_score

# Load dataset
df = sns.load_dataset("penguins")

# Remove missing values
df = df.dropna()

# Encode target variable
le = LabelEncoder()
df['species'] = le.fit_transform(df['species'])

# Features and target
X = df.drop('species', axis=1)

# Convert categorical columns
X = pd.get_dummies(X)

y = df['species']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Build model
model = DecisionTreeClassifier()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
precision = precision_score(
    y_test,
    y_pred,
    average='weighted'
)

auc = roc_auc_score(
    y_test,
    model.predict_proba(X_test),
    multi_class='ovr'
)

# Output
print("Decision Tree Model Results")
print("---------------------------")
print("Precision:", precision)
print("AUC Score:", auc)