import joblib
import mlflow
import mlflow.sklearn
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score

# Charger données vectorisées
X_train, y_train = joblib.load("data/features/train_features.joblib")
X_test, y_test = joblib.load("data/features/test_features.joblib")

# Suivi MLflow
mlflow.set_experiment("CallCenterAI-TFIDF-SVM")

with mlflow.start_run():
    # Entraînement LinearSVC
    base_svm = LinearSVC(random_state=42)
    model = CalibratedClassifierCV(base_svm, cv=5)  # calibration pour proba
    model.fit(X_train, y_train)

    # Prédictions
    y_pred = model.predict(X_test)

    # Évaluation
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"✅ Accuracy: {acc:.4f}, F1: {f1:.4f}")

    # Log MLflow
    mlflow.log_param("model", "LinearSVC + TF-IDF")
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_weighted", f1)

    # Sauvegarde du modèle
    joblib.dump(model, "models/svm_tfidf.joblib")
    mlflow.sklearn.log_model(model, "svm_model")

print("✅ Modèle SVM entraîné et sauvegardé")
