# BERT Wikipedia Pretraining + SST-2 Fine-Tuning

This repository contains an end-to-end implementation of a **BERT-style model** that is first **pretrained on Wikipedia** using **Masked Language Modeling (MLM)** and **Next Sentence Prediction (NSP)** tasks, and then **fine-tuned** for **sentiment analysis** on the **SST-2 dataset**.

---

## Repository Structure

```
Case_bert/
├── notebooks/
│   ├── BERT.ipynb                          # Main notebook: full workflow (pretrain + fine-tune + evaluation)
│   ├── checkpoints/                        # Folder automatically created by the notebook
│       ├── bert_small_pretrained.pt        # Saved pretrained model weights
│       └── cls_head_sst2.pt                # Saved fine-tuned classification head
│   ├── runs/
│       └── report_sst2.json                # JSON report summarizing pretraining & fine-tuning metrics
│
├── src/
│   ├── tokenizer.py                        # Adapter for Hugging Face tokenizers (HFTokenizerAdapter)
│   ├── utils.py                            # Helper utilities (set_seed, WarmupLinearSchedule, etc.)
│   ├── mask.py                             # MLM masking logic for randomly masking tokens
│   └── modeling_bert/
│       └── bert.py                         # Lightweight BERT architecture (embeddings, encoder, forward passes)
│
├── data/
│   ├── train-00000-of-00001.parquet        # SST-2 training split (converted to Parquet)
│   ├── validation-00000-of-00001.parquet   # SST-2 validation split
│   ├── test-00000-of-00001.parquet         # SST-2 test split
│
└── README.md                       # (You are here)
```

---

## Workflow Overview

### 1. Environment Setup
The notebook begins by importing dependencies, setting cache directories (for Hugging Face, NLTK, etc.), and verifying CUDA availability.  
It ensures all paths are redirected to the local `D:\` drive and creates missing folders automatically. You could omit these steps if you don't wish to change to another drive.

### 2. Configuration
All experiment parameters (model size, training steps, learning rates, batch size, device, etc.) are centralized in a `Config` dataclass for easy modification.

### 3. Pretraining Phase
- **Dataset:** Wikipedia (via Hugging Face `wikimedia/wikipedia` dataset).  
- **Tasks:**
  - **MLM (Masked Language Modeling)** — randomly mask 15% of tokens and train to predict them.
  - **NSP (Next Sentence Prediction)** — predict whether the second sentence follows the first.  
- **Custom dataset:** `WikiPairDataset` builds input pairs (`[CLS] A [SEP] B [SEP]`) and applies masking.  
- **Model:** A custom small BERT model implemented in `src/modeling_bert/bert.py`.  
- **Output:** Model learns contextual token representations and sentence-level semantics.

### 4. Fine-Tuning Phase (SST-2)
- **Dataset:** Stanford Sentiment Treebank v2 (converted to Parquet).  
- **Model:** Adds a 2-class linear head on top of the pretrained encoder.  
- **Optimization:** Uses `AdamW` with a warmup linear schedule.  
- **Metrics:** Tracks training loss, validation loss, and validation accuracy per epoch.  
- **Outputs:**
  - Plots for loss curves and validation accuracy.
  - Fine-tuned checkpoints saved to `/checkpoints/`.

### 5. Evaluation & Analysis
The notebook includes:
- Precision, recall, F1, and confusion matrix metrics.
- Reliability diagram & Expected Calibration Error (ECE) to measure probability calibration.
- Threshold sweep for finding the optimal decision boundary.
- Inference on the SST-2 test set with prediction export (`sst2_test_predictions.csv`).

---

## Source Code Modules

| File | Description |
|------|--------------|
| **`src/tokenizer.py`** | Wraps Hugging Face tokenizer to encode/decode text, get vocab size, and special token IDs. |
| **`src/mask.py`** | Implements random token masking logic used for MLM pretraining. |
| **`src/utils.py`** | Contains reproducibility setup (`set_seed`) and learning rate scheduler (`WarmupLinearSchedule`). |
| **`src/modeling_bert/bert.py`** | Defines a minimal BERT model: embedding layer, multi-head self-attention encoder, and pretraining heads. |

---

## Outputs

| Path | Description |
|------|--------------|
| **`checkpoints/bert_small_pretrained.pt`** | Weights after MLM + NSP pretraining. |
| **`checkpoints/cls_head_sst2.pt`** | Linear classification head after fine-tuning. |
| **`runs/report_sst2.json`** | Summary JSON containing losses, accuracies, and hyperparameters. |
| **`sst2_test_predictions.csv`** | CSV with predictions (`idx`, `prediction`, `prob_pos`) for SST-2 test set. |

---

## How to Reproduce

1. **Create the environment**
   ```bash
   conda create -n bert python=3.10 -y
   conda activate bert
   pip install -r requirements.txt
   ```

2. **Open the notebook**
   ```
   notebooks/BERT.ipynb
   ```

3. **Run all cells**  
   The notebook automatically:
   - Downloads Wikipedia and SST-2 datasets (or loads local copies).  
   - Pretrains, fine-tunes, evaluates, and saves all results.

---

## Notes & Extensions
- The project intentionally uses **small BERT dimensions** for faster experimentation.  
- You can extend it by:
  - Changing `cfg.hf_name` to use a different tokenizer (e.g. `bert-base-cased`).
  - Increasing `d_model`, `num_layers`, or `num_heads` for larger models.
  - Adding multi-dataset fine-tuning for transfer learning experiments.
- The notebook now includes rich diagnostic tools: validation metrics, calibration (ECE), and threshold optimization.