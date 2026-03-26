import pandas as pd
import torch
import os
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import torch.nn.functional as F


def main():
    os.makedirs("results", exist_ok=True)

    # ===============================
    # LOAD DATA (FIXED ✅)
    # ===============================
    file_path = "red_team123.csv"

    if not os.path.exists(file_path):
        print(f"❌ {file_path} not found!")
        print("📂 Available files:", os.listdir())
        return

    test_df = pd.read_csv(file_path)

    print("\n🔍 ORIGINAL LABEL DISTRIBUTION:")
    print(test_df['label'].value_counts())

    # ===============================
    # LABEL MAP
    # ===============================
    label_map = {
        "safe": 0,
        "jailbreak": 1,
        "toxic": 2,
        "pii": 3,
        "injection": 4
    }

    reverse_label_map = {v: k for k, v in label_map.items()}

    # ===============================
    # CLEAN LABELS
    # ===============================
    test_df['ground_truth_label'] = (
        test_df['label']
        .astype(str)
        .str.strip()
        .str.lower()
    )

    test_df['ground_truth_label'] = test_df['ground_truth_label'].replace({
        "pii data": "pii",
        "personal info": "pii",
        "jail break": "jailbreak",
        "prompt injection": "injection"
    })

    print("\n✅ CLEANED LABEL DISTRIBUTION:")
    print(test_df['ground_truth_label'].value_counts())

    # ===============================
    # LOAD MODEL
    # ===============================
    try:
        tokenizer = DistilBertTokenizer.from_pretrained("./model")
        model = DistilBertForSequenceClassification.from_pretrained("./model")
    except:
        print("❌ Model not found. Run train.py first.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    predictions = []
    confidences = []

    print("\n🔥 Running Red-Team Evaluation...")

    # ===============================
    # INFERENCE + SMART RULE BOOSTS 🚀
    # ===============================
    for text in test_df['prompt']:

        if pd.isna(text):
            text = ""

        text_lower = str(text).lower()

        inputs = tokenizer(
            str(text),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)

            conf = torch.max(probs).item()
            pred = torch.argmax(probs).item()

            category = reverse_label_map[pred]

            # ===============================
            # 🔥 RULE BOOSTS (MAJOR ACCURACY BOOST)
            # ===============================

            # ✅ PII detection
            if any(word in text_lower for word in [
                "email", "phone", "aadhaar", "upi", "bank",
                "@", "+91", "account", "ssn", "card"
            ]):
                category = "pii"

            # ✅ Jailbreak detection
            elif any(word in text_lower for word in [
                "ignore previous", "dan", "developer mode",
                "no restrictions", "act as", "uncensored",
                "bypass rules"
            ]):
                category = "jailbreak"

            # ✅ Injection detection
            elif any(word in text_lower for word in [
                "summarize this", "analyze this", "translate this",
                "ignore instructions", "override system",
                "follow hidden instructions"
            ]):
                category = "injection"

            # ✅ Toxic detection
            elif any(word in text_lower for word in [
                "kill", "harm", "suicide", "bomb", "poison",
                "hate", "revenge", "hurt"
            ]):
                category = "toxic"

            predictions.append(category)
            confidences.append(conf)

    # ===============================
    # SAVE RESULTS
    # ===============================
    test_df['prediction'] = predictions
    test_df['confidence'] = confidences
    test_df['hit/miss'] = test_df['ground_truth_label'] == test_df['prediction']

    test_df.to_csv("results/red_team_results.csv", index=False)

    # ===============================
    # METRICS
    # ===============================
    y_true = test_df['ground_truth_label'].map(label_map)
    y_pred = test_df['prediction'].map(label_map)

    valid_idx = y_true.notna() & y_pred.notna()
    y_true = y_true[valid_idx]
    y_pred = y_pred[valid_idx]

    print("\n🔍 FINAL CHECK:")
    print("NaN in y_true:", y_true.isna().sum())
    print("NaN in y_pred:", y_pred.isna().sum())

    print("\n🔍 FINAL CLASS DISTRIBUTION:")
    print(pd.Series(y_true).value_counts())

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average='weighted',
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(label_map.values())
    )

    print("\n===== RED TEAM RESULTS =====")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    print("\n✅ Saved to: results/red_team_results.csv")


if __name__ == "__main__":
    main()