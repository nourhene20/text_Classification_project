import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Charger les données
train = pd.read_csv("data/cleaned/train.csv")
test = pd.read_csv("data/cleaned/test.csv")

# Initialiser TF-IDF
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2),
    stop_words="english"   # mets None si ton texte est en français
)

# Vectorisation sur la colonne "Document"
X_train = vectorizer.fit_transform(train["Document"])
X_test = vectorizer.transform(test["Document"])

y_train = train["Topic_group"]
y_test = test["Topic_group"]

# Créer les dossiers si besoin
os.makedirs("data/features", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Sauvegarder les features + labels
joblib.dump((X_train, y_train), "data/features/train_features.joblib")
joblib.dump((X_test, y_test), "data/features/test_features.joblib")

# Sauvegarder le vectorizer
joblib.dump(vectorizer, "models/vectorizer.joblib")

print("✅ Vectorisation terminée : features et vectorizer sauvegardés")
