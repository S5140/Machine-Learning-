
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 1. Load Data
data = load_iris()
X = data.data
y = data.target

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Different Tree Depths
depths = [2, 3, 5, None]

# 4. Train and Compare Models
print("--- Decision Tree Accuracy ---")

for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Depth {depth}: {accuracy:.4f}")
