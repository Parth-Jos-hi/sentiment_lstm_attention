import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMAttentionSentimentModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True
        )

        self.attention = nn.Linear(hidden_dim, 1)
        self.fc = nn.Linear(hidden_dim, 2)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)

        scores = self.attention(lstm_out)
        weights = F.softmax(scores.squeeze(-1), dim=1)

        context = torch.sum(
            lstm_out * weights.unsqueeze(-1),
            dim=1
        )

        output = self.fc(context)
        return output, weights
