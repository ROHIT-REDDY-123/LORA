import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset
from torch.utils.data import DataLoader

from utils import compute_accuracy, count_trainable_parameters, get_gpu_memory_usage


def load_sst2(split="train"):
    dataset = load_dataset("glue", "sst2", split=split)
    return dataset


def train_lora(
        model_name="google/flan-t5-small",
        output_dir="lora_adapter",
        epochs=3,
        batch_size=8,
        learning_rate=5e-4,
        rank=8):

    print("Loading dataset...")
    train_dataset = load_sst2("train")

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # LoRA configuration
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        inference_mode=False,
        r=rank,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q", "v"]
    )

    model = get_peft_model(model, peft_config)
    model.train()

    print("Trainable parameters:", count_trainable_parameters(model))

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    def collate_fn(batch):
        inputs = ["sst2 sentence: " + item["sentence"] for item in batch]
        labels = ["positive" if item["label"] == 1 else "negative" for item in batch]

        model_inputs = tokenizer(
            inputs,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        label_tokens = tokenizer(
            labels,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        return model_inputs, label_tokens["input_ids"]

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    print("Starting training...")

    for epoch in range(epochs):

        total_loss = 0

        for step, (inputs, labels) in enumerate(train_loader):

            optimizer.zero_grad()

            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=labels
            )

            loss = outputs.loss
            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            if step % 100 == 0:
                print(f"Step {step} Loss {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print("Average Loss:", round(avg_loss, 4))

    print("\nSaving LoRA adapter...")
    model.save_pretrained(output_dir)

    print("Saved to:", output_dir)

    print("\nFinal Stats")
    print("Trainable parameters:", count_trainable_parameters(model))
    print("Peak GPU memory usage:", get_gpu_memory_usage(), "MB (CPU mode)")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--model", default="google/flan-t5-small")
    parser.add_argument("--output", default="lora_adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rank", type=int, default=8)

    args = parser.parse_args()

    train_lora(
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        rank=args.rank
    )