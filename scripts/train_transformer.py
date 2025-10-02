import pandas as pd
import mlflow
import mlflow.transformers
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import evaluate
import numpy as np

# Charger dataset nettoyé
train_df = pd.read_csv("data/train_clean.csv")
test_df = pd.read_csv("data/test_clean.csv")

# Convertir en Dataset HuggingFace
train_dataset = Dataset.from_pandas(train_df[["clean_text", "Topic_group"]])
test_dataset = Dataset.from_pandas(test_df[["clean_text", "Topic_group"]])

# Labels uniques
labels = sorted(train_df["Topic_group"].unique())
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

# Encoder labels
train_dataset = train_dataset.map(lambda e: {"label": label2id[e["Topic_group"]]})
test_dataset = test_dataset.map(lambda e: {"label": label2id[e["Topic_group"]]})

# Tokenizer
model_name = "distilbert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["clean_text"], padding="max_length", truncation=True)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
test_dataset = test_dataset.rename_column("label", "labels")
train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Charger modèle
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

# Évaluation
metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1 = metric.compute(predictions=preds, references=labels, average="weighted")
    acc = (preds == labels).mean()
    return {"accuracy": acc, "f1_weighted": f1["f1"]}

# Training
training_args = TrainingArguments(
    output_dir="models/transformer",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="logs",
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# MLflow
mlflow.set_experiment("CallCenterAI-Transformer")

with mlflow.start_run():
    trainer.train()
    metrics = trainer.evaluate()
    mlflow.log_params(training_args.to_dict())
    mlflow.log_metrics(metrics)
    model.save_pretrained("models/transformer")
    tokenizer.save_pretrained("models/transformer")
    mlflow.transformers.log_model(transformers_model=model, artifact_path="transformer_model")

print("✅ Transformer fine-tuné et sauvegardé")
