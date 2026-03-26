# 🔐 SmartGuard — LLM Firewall / Guardrails

## 🚀 Overview

SmartGuard is a lightweight CPU-based LLM firewall that classifies user prompts as safe or unsafe before they are sent to a language model.

The system detects:

* Jailbreak attempts
* Toxic content
* PII (Personally Identifiable Information)
* Prompt injection attacks

---

## 🧠 Track Choice

**Track B — Fine-tuned DistilBERT**

### Why this model?

* Lightweight and efficient on CPU
* Fast inference for real-time usage
* Better contextual understanding than keyword-based filters
* Improved performance after training

---

## ⚙️ System Architecture

1. User Input
2. Prompt Classifier (DistilBERT)
3. Threshold Decision
4. Output (Safe / Unsafe + Category + Confidence)
5. Dashboard (Streamlit UI)

---

## 📊 Model Results

### 🟢 Evaluation (Test/Eval Dataset)

* Accuracy: **86% – 93%**
* Strong performance on structured dataset
* Good classification across all categories

---

### 🔴 Red-Team Testing (Adversarial Prompts)

* Accuracy: **76% – 82%**
* Lower performance due to:

  * Indirect prompts
  * Adversarial phrasing
  * Real-world complexity

---

### 📈 Key Insight

* Model performs well on standard data
* Performance drops on adversarial inputs
* Shows realistic limitations of guardrail systems

---

## ⚡ Latency

* Model: DistilBERT
* Hardware: CPU
* **P95 Latency: ~120–180 ms**

Suitable for real-time usage.

---

## ❌ Failure Cases

The model struggles with:

* Indirect jailbreak prompts
* Mixed-language inputs
* Obfuscated harmful intent

---

## 📂 Dataset Organization

### 📁 Root Folder (SESA/)

* `Train_dataset(1106).xlsx` → Original dataset used for training

---

### 📁 `data/`

* `train.csv` → Training split
* `test.csv` → Testing split
* `eval.csv` → Validation split

---

### 📁 `results/`

* Stores model outputs after testing
* Includes predictions, confidence scores, and hit/miss

---

### 🧠 Notes

* Dataset includes 5 categories:

  * safe, jailbreak, toxic, PII, injection
* Data was split to avoid overfitting and ensure fair evaluation

---

## 🧪 Red-Team Testing

* Adversarial prompts used to test real-world robustness
* Run using:

```bash id="j8k2f1"
python red_team_test.py
```

* Results stored in:

```id="w4p9m2"
results/
```

---

## ▶️ Quick Run (≤ 5 Commands) ✅

```bash id="k3l7x9"
git clone https://github.com/YOUR_USERNAME/SmartGuard-LLM-Firewall.git
cd SmartGuard-LLM-Firewall
pip install -r requirements.txt
streamlit run app.py
```

👉 Launches the interactive firewall dashboard

---

## 🔬 Full Pipeline (Optional)

### Train Model

```bash id="a7d3m1"
python train.py
```

### Evaluate Model

```bash id="n5r2t8"
python eval.py
```

### Run Red-Team Testing

```bash id="q9x6v4"
python red_team_test.py
```

---

## 📁 Project Structure

```id="c2m8z5"
SESA/
│
├── train.py
├── eval.py
├── red_team_test.py
├── app.py
├── requirements.txt
├── README.md
├── Train_dataset(1106).xlsx
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── eval.csv
│
├── results/
│
├── models/
│   └── model.pt
```

---

## 📁 Files Included

* `train.py` → Model training
* `eval.py` → Model evaluation
* `red_team_test.py` → Red-team testing
* `app.py` → Streamlit dashboard

---

## 🧠 Training Details

* Model: DistilBERT
* Loss Function: CrossEntropy
* Optimizer: AdamW
* Epochs: 3
* Batch Size: 16

---

## 🚀 Future Improvements

* Improve robustness against adversarial prompts
* Add multilingual support
* Increase dataset size
* Use ensemble models

---

## 📌 Conclusion

SmartGuard demonstrates that a lightweight fine-tuned model can effectively detect harmful prompts while maintaining low latency.

However, performance on adversarial inputs highlights the challenges of building robust LLM guardrails in real-world scenarios.

---
