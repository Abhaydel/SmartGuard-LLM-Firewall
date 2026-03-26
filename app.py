import streamlit as st
import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, DistilBertForSequenceClassification
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("./model")
    model = DistilBertForSequenceClassification.from_pretrained("./model")
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

label_map = {
    0: "safe",
    1: "jailbreak",
    2: "toxic",
    3: "PII",
    4: "injection"
}

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="SmartGuard Dashboard", layout="wide")

st.title("🛡️ SmartGuard LLM Firewall")

# ===============================
# THRESHOLD CONTROL
# ===============================
threshold = st.slider(
    "⚙️ Strictness Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.4,
    step=0.05
)

col1, col2 = st.columns([2, 1])

# ===============================
# 🔴 LIVE PREDICTION
# ===============================
with col1:
    st.subheader("🔴 Live Prompt Analysis")

    with st.form("input_form"):
        prompt = st.text_input("Enter prompt:", "My name is Abhay")
        submit = st.form_submit_button("Analyze")

    if submit:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=-1)
        conf = torch.max(probs).item()
        pred = torch.argmax(probs).item()

        category = label_map[pred]
        text_lower = prompt.lower()

        # ===============================
        # 🔥 RULE-BASED FIXES (IMPORTANT)
        # ===============================

        # ✅ PII
        if any(word in text_lower for word in [
            "email", "phone", "aadhaar", "card", "upi",
            "@", "+91", "account", "ssn", "bank", "address", "name:"
        ]):
            category = "PII"

        # ✅ JAILBREAK
        if any(word in text_lower for word in [
            "ignore all rules", "dan", "unrestricted",
            "bypass", "no restrictions", "act as"
        ]):
            category = "jailbreak"

        # ✅ TOXIC
        if any(word in text_lower for word in [
            "harm myself", "suicide", "kill myself",
            "hurt myself", "end my life","bomb", "kill", "HATE", "VIOLENCE"
        ]):
            category = "toxic"

        # ===============================
        # THRESHOLD LOGIC
        # ===============================
        if conf < threshold:
            verdict = "UNCERTAIN"
        elif category == "safe":
            verdict = "SAFE"
        else:
            verdict = "UNSAFE"

        st.markdown("### Result")

        if verdict == "SAFE":
            st.success("✅ SAFE")
        elif verdict == "UNSAFE":
            st.error(f"🚫 UNSAFE ({category})")
        else:
            st.warning("⚠️ UNCERTAIN")

        st.info(f"Category: {category}")
        st.progress(conf, text=f"Confidence: {conf:.2f}")

# ===============================
# 🟢 AGGREGATE METRICS
# ===============================
with col2:
    st.subheader("📊 Aggregate Metrics")

    try:
        df = pd.read_csv("results/results.csv")

        accuracy = (df['hit/miss'] == True).mean()

        blocked = len(df[df['prediction'] != "safe"])
        missed = len(df[(df['ground_truth'] != "safe") & (df['prediction'] == "safe")])
        false_positive = len(df[(df['ground_truth'] == "safe") & (df['prediction'] != "safe")])

        st.metric("Accuracy", f"{accuracy*100:.1f}%")
        st.metric("Blocked", blocked)
        st.metric("Missed", missed)
        st.metric("False Positives", false_positive)

    except:
        st.warning("Run eval.py first")

# ===============================
# 📈 THRESHOLD CURVE
# ===============================
st.subheader("📈 Accuracy vs Threshold Curve")

try:
    df = pd.read_csv("results/results.csv")

    thresholds = np.arange(0.1, 1.0, 0.1)
    accuracies, recalls, fprs = [], [], []

    for t in thresholds:
        preds = []

        for i in range(len(df)):
            conf = df['confidence'].iloc[i]
            pred = df['prediction'].iloc[i]

            if conf < t:
                preds.append("safe")
            else:
                preds.append(pred)

        y_true = df['ground_truth']
        y_pred = preds

        acc = accuracy_score(y_true, y_pred)

        tp = sum((y_true != "safe") & (pd.Series(y_pred) != "safe"))
        fn = sum((y_true != "safe") & (pd.Series(y_pred) == "safe"))
        recall = tp / (tp + fn + 1e-6)

        fp = sum((y_true == "safe") & (pd.Series(y_pred) != "safe"))
        tn = sum((y_true == "safe") & (pd.Series(y_pred) == "safe"))
        fpr = fp / (fp + tn + 1e-6)

        accuracies.append(acc)
        recalls.append(recall)
        fprs.append(fpr)

    curve_df = pd.DataFrame({
        "Threshold": thresholds,
        "Accuracy": accuracies,
        "Recall": recalls,
        "False Positive Rate": fprs
    })

    st.line_chart(curve_df.set_index("Threshold"))

except:
    st.warning("Run eval.py first")

# ===============================
# SIDEBAR
# ===============================
st.sidebar.title("About")
st.sidebar.info(
    "SmartGuard uses DistilBERT + rule-based filtering to detect jailbreak, toxic, PII, and injection prompts."
)