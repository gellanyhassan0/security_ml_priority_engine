import joblib
from engine import train_model
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

model, X_test, y_test = train_model()
pred = model.predict(X_test)
print("DEMO DATA ONLY — metrics are not production performance.")
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(
    y_test, pred, labels=["Critical", "High", "Medium", "Low"]
))
joblib.dump(model, "priority_model.joblib")
print("Saved priority_model.joblib")
