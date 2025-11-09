from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
import evaluate

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "sentiment-distilbert"
BATCH_SIZE = 16
EPOCHS = 2
MAX_LEN = 128


def compute_metrics(pred):
    metric_acc = evaluate.load("accuracy")
    logits, labels = pred
    preds = np.argmax(logits, axis=-1)
    return metric_acc.compute(predictions=preds, references=labels)


def main():
    # 1) Load dataset
    ds = load_dataset("imdb")

    # 2) Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess(examples):
        return tokenizer(
            examples["text"], truncation=True, padding="max_length", max_length=MAX_LEN
        )

    tokenized = ds.map(preprocess, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format("torch")

    # 3) Load model
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # 4) Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_steps=50,
        save_total_limit=2,
        push_to_hub=False  # just to avoid any accidental uploads
    )

    # 5) Trainer setup
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 6) Start training
    trainer.train()

    # 7) Save model and tokenizer
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()