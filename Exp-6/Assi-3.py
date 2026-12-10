
import matplotlib.pyplot as plt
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

# 3. Define Tree Depths
depths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

train_accuracy = []
test_accuracy = []

# 4. Train Models for Different Depths
for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth, random_state=42
    )

    model.fit(X_train, y_train)

    # Training Accuracy
    train_pred = model.predict(X_train)
    train_accuracy.append(
        accuracy_score(y_train, train_pred)
    )

    # Testing Accuracy
    test_pred = model.predict(X_test)
    test_accuracy.append(
        accuracy_score(y_test, test_pred)
    )

# 5. Print Results
print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

# 6. Plot Graph
plt.plot(depths, train_accuracy, marker="o",
         label="Training Accuracy")

plt.plot(depths, test_accuracy, marker="o",
         label="Testing Accuracy")

plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Tree Depth")
plt.legend()
plt.grid()
plt.show()
