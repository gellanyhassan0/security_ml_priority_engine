from engine import train_model
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import numpy as np

model, X_test, y_test = train_model()
pred = model.predict(X_test)
print("Holdout classification report (synthetic demonstration data):")
print(classification_report(y_test, pred, zero_division=0))
print("Confusion matrix order: Critical, High, Medium, Low")
print(confusion_matrix(y_test, pred, labels=["Critical","High","Medium","Low"]))
print("\nInterpretation:")
print("- Inspect Critical/High recall first: missed urgent items are costly.")
print("- Also measure precision to avoid overwhelming analysts.")
print("- Evaluate on time-separated, analyst-labelled production data before deployment.")
