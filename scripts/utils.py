import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score

def load_sst2(split: str = "validation"):
    """Load the SST-2 split from the GLUE benchmark.
    Returns a HuggingFace Dataset object.
    """
    return load_dataset("glue", "sst2", split=split)

def compute_accuracy(preds, labels):
    """Compute accuracy given predictions and true labels."""
    return accuracy_score(labels, preds)

def count_trainable_parameters(model):
    """Return the number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_gpu_memory_usage():
    """Return the maximum GPU memory allocated (in MB) for the current process.
    Requires torch.cuda to be available.
    """
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0
