# LORA Fine-tuning Project

## Overview
This project implements **Low-Rank Adaptation (LORA)** fine-tuning for sentiment classification on the SST-2 dataset using the Flan-T5 model. LORA is a parameter-efficient fine-tuning technique that significantly reduces the number of trainable parameters while maintaining model performance.

## Project Structure
```
LORA project/
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── scripts/
    ├── baseline.py          # Baseline model evaluation without LORA
    ├── lora_finetune.py      # LORA fine-tuning script
    ├── evaluate.py           # Model evaluation script
    ├── utils.py              # Utility functions
    └── __pycache__/          # Python cache directory
```

## Dependencies
The project requires the following Python packages (see `requirements.txt`):
- **torch** - Deep learning framework
- **transformers** - Pre-trained models and tokenizers
- **datasets** - Dataset loading utilities
- **peft** - Parameter-Efficient Fine-Tuning library (includes LORA)
- **accelerate** - Distributed training and inference utilities
- **scikit-learn** - Machine learning metrics and utilities

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd "d:\LORA project"
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - **Windows:**
     ```bash
     venv\Scripts\Activate.ps1
     ```
   - **Unix/Linux/Mac:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Baseline Evaluation
Evaluate the base Flan-T5 model on sentiment classification without fine-tuning:
```bash
python scripts/baseline.py
```
This script performs zero-shot evaluation on the SST-2 dataset using the `google/flan-t5-small` model.

### 2. LORA Fine-tuning
Fine-tune the Flan-T5 model using LORA adapters:
```bash
python scripts/lora_finetune.py
```

**Configurable parameters:**
- `--model_name` - Model to fine-tune (default: `google/flan-t5-small`)
- `--output_dir` - Directory to save LORA adapters (default: `lora_adapter`)
- `--epochs` - Number of training epochs (default: 3)
- `--batch_size` - Training batch size (default: 8)
- `--learning_rate` - Learning rate for optimizer (default: 5e-4)
- `--rank` - LORA rank for low-rank decomposition (default: 8)

Example with custom parameters:
```bash
python scripts/lora_finetune.py --rank 16 --epochs 5 --batch_size 16
```

### 3. Model Evaluation
Evaluate a trained LORA model or baseline model:
```bash
python scripts/evaluate.py [--model_path] [--split] [--use_lora]
```

**Parameters:**
- `--model_path` - Path to model (base model name or LORA adapter directory)
- `--split` - Dataset split to evaluate (default: `validation`)
- `--use_lora` - Enable LORA adapter loading (flag, default: False)

Example with LORA adapter:
```bash
python scripts/evaluate.py --model_path lora_adapter --use_lora
```

## File Descriptions

### baseline.py
Provides zero-shot evaluation of the base Flan-T5 model on SST-2 sentiment classification without any fine-tuning. Useful for establishing a baseline performance metric.

### lora_finetune.py
Implements LORA fine-tuning on the Flan-T5 model for sentiment classification. Key features:
- Loads SST-2 training dataset from the GLUE benchmark
- Configures LORA with customizable rank and dropout
- Targets Q (query) and V (value) projection modules
- Trains with AdamW optimizer
- Tracks trainable parameters and GPU memory usage

### evaluate.py
Evaluates model performance on sentiment classification tasks. Features:
- Supports both baseline and LORA-adapted models
- Uses instruction-based prompting for better results
- Computes accuracy on the specified dataset split
- Works with different dataset splits (train, validation, test)

### utils.py
Provides utility functions:
- `load_sst2(split)` - Load SST-2 dataset splits
- `compute_accuracy(preds, labels)` - Calculate accuracy metrics
- `count_trainable_parameters(model)` - Count trainable parameters
- `get_gpu_memory_usage()` - Monitor GPU memory allocation

## Model Architecture
- **Base Model:** Flan-T5-Small (~80M parameters)
- **LORA Configuration:**
  - Task Type: Sequence-to-Sequence Language Modeling
  - Target Modules: Query (Q) and Value (V) projections
  - LORA Rank: 8 (configurable)
  - LORA Alpha: 32
  - Dropout: 0.1

## Dataset
- **Dataset:** SST-2 (Stanford Sentiment Treebank v2) from GLUE benchmark
- **Task:** Binary sentiment classification (positive/negative)
- **Train/Val/Test splits:** Available via HuggingFace Datasets

## Requirements and Performance
- **GPU Memory:** ~2-4GB (for fine-tuning with batch size 8)
- **Training Time:** ~5-15 minutes for 3 epochs (depending on hardware)
- **Inference:** Fast and efficient with LORA adapters (~99% parameter reduction compared to full fine-tuning)

## Notes
- LORA adapters are saved in the `lora_adapter/` directory by default
- The project uses CPU for some evaluation steps by default in baseline.py
- All models are loaded from HuggingFace Model Hub automatically on first run
- Requires internet connectivity for initial model and dataset downloads

## License
This project is provided as-is for educational and research purposes.

## References
- LORA Paper: https://arxiv.org/abs/2106.09685
- PEFT Library: https://github.com/huggingface/peft
- Transformers Library: https://huggingface.co/transformers/
- SST-2 Dataset: https://nlp.stanford.edu/sentiment/
