import pandas as pd
from sklearn.model_selection import train_test_split



df = pd.read_csv("data/cleaned/tickets_clean.csv")


train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["Topic_group"]
)


train.to_csv("data/cleaned/train.csv", index=False)
test.to_csv("data/cleaned/test.csv", index=False)

print("✅ Données divisées en train.csv et test.csv")
