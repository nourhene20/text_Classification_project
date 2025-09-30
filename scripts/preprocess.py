import panda as pan

df=pan.read_csv("data/raw/archive/all_tickets_processed_improved_v3.csv")
df=pan.drpna()
df=pan.drop_duplicates()

df.to_csv("data/cleaned/tickets_clean.csv",index=False)
print("✅ Données nettoyées et sauvegardées dans data/processed/")