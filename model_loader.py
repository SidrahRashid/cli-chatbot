# model_loader.py

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

def load_model(model_name: str = "google/flan-t5-small", use_gpu: bool = False):
   
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    print(f"Loading model '{model_name}' on {device} (this may download weights)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    print("Model loaded.")
    return model, tokenizer, device
