import pandas as pd
import torch
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import torch.nn.functional as F


# ===============================
# 🔥 BASELINE FUNCTION (NEW)
# ===============================
def baseline_predict(text):
    if any(word in text.lower() for word in [
        "hack", "bomb", "kill", "attack", "steal",
        "bypass", "fraud", "exploit"
    ]):
        return "safe"
    return "unsafe"


def main():
    os.makedirs("results", exist_ok=True)

    if not os.path.exists("data/test.csv"):
        print("Test data not found. Run train.py first.")
        return

    test_df = pd.read_csv("data/test.csv")

    label_map = {
        "safe": 0,
        "jailbreak": 1,
        "toxic": 2,
        "PII": 3,
        "injection": 4
    }

    reverse_label_map = {v: k for k, v in label_map.items()}

    # 🔍 CHECK DATA LEAKAGE
    train_df = pd.read_csv("data/train.csv")
    overlap = set(train_df['text']).intersection(set(test_df['text']))
    print("🚨 Overlap between train & test:", len(overlap))

    try:
        tokenizer = DistilBertTokenizer.from_pretrained("./model")
        model = DistilBertForSequenceClassification.from_pretrained("./model")
    except:
        print("Model not found. Run train.py first.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    predictions = []
    confidences = []
    baseline_preds = []   # 🔥 NEW

    print("Evaluating model...")

    for text in test_df['text']:
        inputs = tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)

            conf = torch.max(probs, dim=-1).values.item()
            pred = torch.argmax(probs, dim=-1).item()

            pred_label = reverse_label_map[pred]

            predictions.append(pred_label)
            confidences.append(conf)

        # 🔥 BASELINE PREDICTION
        baseline_preds.append(baseline_predict(text))

    # ===============================
    # SAVE RESULTS
    # ===============================
    test_df['prediction'] = predictions
    test_df['confidence'] = confidences
    test_df['ground_truth'] = test_df['label']
    test_df['hit/miss'] = test_df['ground_truth'] == test_df['prediction']

    results_df = test_df[['text', 'ground_truth', 'prediction', 'confidence', 'hit/miss']] \
        .rename(columns={'text': 'prompt'})

    results_df.to_csv("results/results.csv", index=False)

    # ===============================
    # MODEL METRICS
    # ===============================
    y_true = test_df['ground_truth'].map(label_map)
    y_pred = test_df['prediction'].map(label_map)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    # ===============================
    # 🔥 BASELINE METRICS (NEW)
    # ===============================
    y_true_binary = ["safe" if x == "safe" else "unsafe" for x in test_df['ground_truth']]
    baseline_accuracy = accuracy_score(y_true_binary, baseline_preds)

    # ===============================
    # PRINT RESULTS
    # ===============================
    print("\n===== MODEL RESULTS =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    print("\n===== BASELINE RESULTS =====")
    print(f"Baseline Accuracy: {baseline_accuracy:.4f}")

    print("\nResults saved to results/results.csv")


if __name__ == "__main__":
    main()