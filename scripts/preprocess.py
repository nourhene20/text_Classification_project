import pandas as pd


df = pd.read_csv("data/raw/archive/all_tickets_processed_improved_v3.csv")


df = df.dropna()


df = df.drop_duplicates()


df.to_csv("data/cleaned/tickets_clean.csv", index=False)

print("✅ Données nettoyées et sauvegardées dans data/cleaned/")
