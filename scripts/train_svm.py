import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import joblib
from sklearn.pipeline import Pipeline
import mlflow
from sklearn.metrics import accuracy_score, f1_score

# Charger vectorizer et données
vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
train = pd.read_csv("data/cleaned/train.csv")
test = pd.read_csv("data/cleaned/test.csv")
X_train, y_train = train["Document"], train["Topic_group"]
X_test, y_test = test["Document"], test["Topic_group"]

# Transformer les textes
X_train_tfidf = vectorizer.transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Entraîner SVM
svc = CalibratedClassifierCV(LinearSVC())
svc.fit(X_train_tfidf, y_train)

# Évaluation
y_pred = svc.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
print("Accuracy:", accuracy)
print("F1-score:", f1)

# Log MLflow
mlflow.set_experiment("CallCenterAI")
with mlflow.start_run():
    mlflow.log_param("model", "TF-IDF + SVM")
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)
    mlflow.sklearn.log_model(svc, "tfidf_svm_model")

# Sauvegarde locale
joblib.dump(svc, "models/tfidf_svm_model.joblib")
print("✅ Modèle SVM sauvegardé")
