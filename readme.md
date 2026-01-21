📘 README.md
# Explainable Sentiment Analysis using LSTM & Attention

This project is built to **deeply understand sequence models** step by step — starting from **LSTM basics** and then extending to **Attention** — without jumping directly to Transformers.

The goal is not just prediction, but also **understanding why the model predicts something**.

---

## 🎯 Project Goal

Given a movie review (text), the system should:
1. Predict **sentiment** (Positive / Negative)
2. Later, highlight **important words** using an Attention mechanism
3. Allow users to test custom reviews using a **Streamlit web app**

---

## 🧠 What You Will Learn

This single project covers **basic → advanced concepts**:

### Phase 1 — LSTM (Foundation)
- Text preprocessing (tokenization, padding)
- Vocabulary creation
- Word embeddings
- LSTM for sequence modeling
- Training loop (forward, loss, backward, optimizer)
- Sentiment prediction

### Phase 2 — Attention (Upgrade)
- Why LSTM alone is not enough
- Using all LSTM outputs (not just last state)
- Attention weights over words
- Explainable predictions

### Bonus
- Model inference on unseen text
- Simple ML web app using Streamlit

---

## 📂 Dataset

**File:** `reviews_large.csv`

**Columns:**
- `review_text` → movie review (text)
- `rating` → integer rating (1–5)

**Label rule used in the project:**
- `rating >= 4` → Positive (1)
- `rating <= 2` → Negative (0)

---

## 🗂️ Project Structure (Simple & Beginner-Friendly)

sentiment_lstm_attention/
│
├── data/
│ └── reviews_large.csv # Dataset
│
├── src/
│ ├── preprocess.py # Text cleaning, tokenization, padding
│ ├── model.py # LSTM (and later Attention) model
│ ├── train.py # Training loop
│ ├── predict.py # Inference on new text
│ └── app.py # Streamlit web app
│
├── readme.md
└── requirements.txt

> ⚠️ Important:  
> There is **only ONE model file**.  
> You will first implement **LSTM**, then **extend the same model with Attention**.

---

## 🚀 How to Run the Project

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt

2️⃣ Train the model
python train.py

3️⃣ Test prediction from terminal
python predict.py

4️⃣ Run Streamlit app
streamlit run app.py