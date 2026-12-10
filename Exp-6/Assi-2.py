
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# 1. Load Data
data = load_iris()
X = data.data
y = data.target

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Initialize Model using Entropy
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

# 4. Train Model
model.fit(X_train, y_train)

# 5. Prediction and Accuracy
y_pred = model.predict(X_test)

print("Accuracy Score:", accuracy_score(y_test, y_pred))

# 6. Visualize Tree
plt.figure(figsize=(14, 8))

plot_tree(
    model,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True,
    fontsize=10
)

plt.title("Decision Tree using Entropy")
plt.show()
