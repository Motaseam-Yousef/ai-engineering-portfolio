import torch
import torch.nn.functional as F
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from dataclasses import dataclass

MODEL_PATH = "./models/reviews-roberta"

# Label mapping: model outputs 0 = Negative, 1 = Positive
LABELS = {0: "Negative", 1: "Positive"}
EMOJIS = {0: "👎", 1: "👍"}


@dataclass
class SentimentResult:
    label: str          # "Positive" or "Negative"
    emoji: str          # 👍 or 👎
    confidence: float   # probability of predicted class (0–1)
    positive_prob: float
    negative_prob: float

    def __str__(self):
        return (
            f"{self.emoji} {self.label}  "
            f"(confidence: {self.confidence:.1%}  |  "
            f"positive: {self.positive_prob:.1%}, negative: {self.negative_prob:.1%})"
        )


_model = None
_tokenizer = None


def _load_model():
    """Lazy-load model and tokenizer once, then cache."""
    global _model, _tokenizer
    if _model is None:
        _model = RobertaForSequenceClassification.from_pretrained(MODEL_PATH)
        _tokenizer = RobertaTokenizer.from_pretrained(MODEL_PATH)
        _model.eval()
    return _model, _tokenizer


def predict(text: str) -> SentimentResult:
    """
    Run sentiment analysis on a single text string.

    Args:
        text: The review or sentence to classify.

    Returns:
        SentimentResult with label, confidence, and full probability breakdown.
    """
    model, tokenizer = _load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits → probabilities
    probs = F.softmax(outputs.logits, dim=-1).squeeze()  # shape: [2]
    neg_prob = probs[0].item()
    pos_prob = probs[1].item()

    predicted_idx = probs.argmax().item()
    label = LABELS[predicted_idx]
    confidence = probs[predicted_idx].item()

    return SentimentResult(
        label=label,
        emoji=EMOJIS[predicted_idx],
        confidence=confidence,
        positive_prob=pos_prob,
        negative_prob=neg_prob,
    )


def predict_batch(texts: list[str]) -> list[SentimentResult]:
    """
    Run sentiment analysis on a list of texts efficiently.

    Args:
        texts: List of strings to classify.

    Returns:
        List of SentimentResult, one per input text.
    """
    model, tokenizer = _load_model()

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs_all = F.softmax(outputs.logits, dim=-1)  # shape: [N, 2]

    results = []
    for probs in probs_all:
        neg_prob = probs[0].item()
        pos_prob = probs[1].item()
        predicted_idx = probs.argmax().item()
        results.append(
            SentimentResult(
                label=LABELS[predicted_idx],
                emoji=EMOJIS[predicted_idx],
                confidence=probs[predicted_idx].item(),
                positive_prob=pos_prob,
                negative_prob=neg_prob,
            )
        )
    return results


if __name__ == "__main__":
    # Quick smoke test
    samples = [
        "This product is absolutely amazing, I love it!",
        "Terrible quality, broke after one day. Total waste of money.",
        "It's okay, nothing special but does the job.",
    ]
    for text in samples:
        result = predict(text)
        print(f'"{text}"\n  → {result}\n')