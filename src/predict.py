import torch
from preprocess import clean_text, text_to_sequence, pad_sequence, prepare_data
from model import LSTMAttentionSentimentModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_PATH = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\data\IMDB Dataset.csv"
MODEL_PATH = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\models\sentiment_lstm.pth"

data = prepare_data(DATASET_PATH)

model = LSTMAttentionSentimentModel(data["vocab_size"]).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

while True:
    text = input("\nEnter review (exit): ")
    if text.lower() == "exit":
        break

    tokens = clean_text(text).split()
    seq = text_to_sequence(clean_text(text), data["word_to_idx"])
    seq = pad_sequence(seq, data["max_len"])

    x = torch.tensor(seq).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output, attn = model(x)
        pred = output.argmax(1).item()

    print("Sentiment:", "Positive" if pred == 1 else "Negative")
    print("Attention:")
    for w, a in zip(tokens, attn[0][:len(tokens)]):
        print(f"{w:15s} -> {a.item():.3f}")

