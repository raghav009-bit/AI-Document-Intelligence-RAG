"""Answer generation with a small local Transformer (FLAN-T5)."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

NOT_FOUND = "I could not find that in the documents."


class Generator:
    def __init__(self, name: str = "google/flan-t5-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()

    def answer(self, question: str, passages: list[dict]) -> str:
        context = "\n".join(p["text"] for p in passages)
        prompt = (f"Answer the question using only the context.\n\n"
                  f"Question: {question}\n\nContext: {context}\n\nAnswer:")
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=128, num_beams=4)
        return self.tokenizer.decode(output[0], skip_special_tokens=True) or NOT_FOUND
