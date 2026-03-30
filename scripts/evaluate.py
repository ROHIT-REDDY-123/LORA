import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from utils import load_sst2, compute_accuracy, count_trainable_parameters, get_gpu_memory_usage


def evaluate_model(model_path: str, split: str = "validation", use_lora: bool = False):

    dataset = load_sst2(split=split)

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")

    if use_lora:
        base_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

    model.eval()

    preds = []
    labels = []

    for example in dataset:

        sentence = example["sentence"]
        label = example["label"]

        # Improved instruction prompt for FLAN models
        prompt = f"""
        Classify the sentiment of the following sentence as positive or negative.

        Sentence: {sentence}

        Answer with one word only: positive or negative.
        """

        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            output_ids = model.generate(**inputs, max_length=5)

        pred_text = tokenizer.decode(output_ids[0], skip_special_tokens=True).lower()

        if "positive" in pred_text:
            pred_label = 1
        else:
            pred_label = 0

        preds.append(pred_label)
        labels.append(label)

    acc = compute_accuracy(labels, preds)

    print(f"Accuracy ({'LoRA' if use_lora else 'Baseline'}): {acc:.4f}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(f"Peak GPU memory usage (MB): {get_gpu_memory_usage():.2f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate baseline or LoRA model on SST-2")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--split", type=str, default="validation", choices=["validation", "test"])
    parser.add_argument("--lora", action="store_true")

    args = parser.parse_args()

    evaluate_model(model_path=args.model_path, split=args.split, use_lora=args.lora)