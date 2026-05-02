from transformers import RobertaForSequenceClassification, RobertaTokenizer
import os

MODEL_NAME = "AnkitAI/reviews-roberta-base-sentiment-analysis"
SAVE_PATH = "./models/reviews-roberta"

def download_model():
    print(f"Downloading model: {MODEL_NAME}")
    print("This may take a few minutes (~500MB)...\n")

    os.makedirs(SAVE_PATH, exist_ok=True)

    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME)
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

    model.save_pretrained(SAVE_PATH)
    tokenizer.save_pretrained(SAVE_PATH)

    print(f"\n✅ Model saved to: {SAVE_PATH}")

if __name__ == "__main__":
    download_model()