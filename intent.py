"""A small PyTorch network, trained here, that separates small talk from questions."""
import torch
from torch import nn

SMALL_TALK = ["hi", "hello there", "hey", "good morning", "how are you", "thanks a lot",
              "thank you", "bye", "see you later", "nice to meet you", "who are you", "good night"]
QUESTIONS = ["what is the refund policy", "explain machine learning", "summarize this document",
             "how does the model work", "when was it released", "list the main features",
             "why is overfitting bad", "who wrote the report", "define gradient descent",
             "give details about pricing", "which algorithm is used", "what are the results"]


class IntentClassifier:
    def __init__(self, embedder, epochs: int = 100):
        torch.manual_seed(42)
        self.embedder = embedder
        x = self._embed(SMALL_TALK + QUESTIONS)
        y = torch.tensor([0] * len(SMALL_TALK) + [1] * len(QUESTIONS))
        self.net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 2))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.01)
        for _ in range(epochs):
            optimizer.zero_grad()
            nn.functional.cross_entropy(self.net(x), y).backward()
            optimizer.step()

    def _embed(self, texts):
        return torch.tensor(self.embedder.encode(texts, normalize_embeddings=True))

    def is_small_talk(self, text: str) -> bool:
        with torch.no_grad():
            return self.net(self._embed([text])).argmax(1).item() == 0
