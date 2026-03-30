import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset
from sklearn.metrics import accuracy_score

def evaluate(model_name: str = "flan-t5-small", split: str = "validation"):
    # Load dataset
    dataset = load_dataset("glue", "sst2", split=split)
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    # Force CPU execution (model stays on CPU)
    preds = []
    labels = []
    for example in dataset:
        text = example["sentence"]
        label = example["label"]
        inputs = tokenizer(text, return_tensors="pt")
        # Ensure inputs are on CPU (no GPU)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_length=5)
        pred_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).lower()
        # Map model output to binary label
        pred_label = 1 if "positive" in pred_text else 0
        preds.append(pred_label)
        labels.append(label)
    acc = accuracy_score(labels, preds)
    print(f"Zero-shot accuracy on SST-2 ({split}): {acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-shot evaluation of flan-t5-small on SST-2")
    parser.add_argument("--model", type=str, default="t5-small", help="Model name or path")
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "test"], help="Dataset split to evaluate")
    args = parser.parse_args()
    evaluate(model_name=args.model, split=args.split)
