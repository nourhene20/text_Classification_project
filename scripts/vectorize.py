import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Charger les données
train = pd.read_csv("data/cleaned/train.csv")
X_train = train["Document"]

# Créer le TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
vectorizer.fit(X_train)

# Sauvegarde
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")
print("✅ Vectorizer sauvegardé")
