import streamlit as st
import torch
from preprocess import clean_text, text_to_sequence, pad_sequence, prepare_data
from model import LSTMAttentionSentimentModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_PATH = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\data\IMDB Dataset.csv"
MODEL_PATH = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\models\sentiment_lstm.pth"

@st.cache_resource
def load_all():
    data = prepare_data(DATASET_PATH)
    model = LSTMAttentionSentimentModel(data["vocab_size"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return data, model

data, model = load_all()

st.title("🎬 IMDB Sentiment Analysis (LSTM + Attention)")

text = st.text_area("Enter a movie review")

if st.button("Predict"):
    tokens = clean_text(text).split()
    seq = text_to_sequence(clean_text(text), data["word_to_idx"])
    seq = pad_sequence(seq, data["max_len"])

    x = torch.tensor(seq).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output, attn = model(x)
        pred = output.argmax(1).item()

    st.success("Positive 😊" if pred == 1 else "Negative 😞")

    attn = attn[0][:len(tokens)].cpu().numpy()

    html = ""
    for w, a in zip(tokens, attn):
        color = int(255 * (1 - a))
        html += f"<span style='background-color: rgb(255,{color},{color})'>{w} </span>"

    st.markdown(html, unsafe_allow_html=True)
