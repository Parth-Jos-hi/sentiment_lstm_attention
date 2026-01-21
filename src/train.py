import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os

from preprocess import prepare_data
from model import LSTMAttentionSentimentModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_PATH = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\data\IMDB Dataset.csv"
MODEL_DIR = r"C:\Users\pc\ML\Models\sentiment_lstm_attention\models"
MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_lstm.pth")

os.makedirs(MODEL_DIR, exist_ok=True)

data = prepare_data(DATASET_PATH)

train_loader = DataLoader(
    TensorDataset(data["X_train"], data["y_train"]),
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(data["X_val"], data["y_val"]),
    batch_size=64
)

model = LSTMAttentionSentimentModel(data["vocab_size"]).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        output, _ = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = model(x)[0].argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {total_loss:.4f} "
        f"Val Acc: {correct/total:.4f}"
    )

torch.save(model.state_dict(), MODEL_PATH)
print("✅ Model saved at:", MODEL_PATH)
