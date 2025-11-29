# What the two reference papers develop and why it is important

This document explains, in practical and implementation‑oriented terms, the procedures and ideas in the two papers referenced in the case:

1. **Vaswani et al. (2017)** — *Attention Is All You Need* (the original Transformer)  
2. **Devlin et al. (2018)** — *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*

For each paper, you’ll find: (a) the core *steps/procedures* the authors propose, (b) what each step is *for* and *why it matters*, and (c) a short “**What to implement in this case**” mapping that ties the paper to your deliverables (small BERT, pretraining, fine‑tuning).

---

## 1) Attention Is All You Need (Transformer)

### 1.1. Core Architectural Procedure

1. **Token & Position Embeddings**  
   - **What**: Convert tokens to dense vectors (lookup table). Add **positional encodings** (fixed sinusoidal in the paper; learned is also common) to inject order information.  
   - **Why**: Self‑attention is order‑agnostic; positional information is required so the model can represent sequences.

2. **Scaled Dot‑Product Attention**  
   - **What**: Given queries **Q**, keys **K**, and values **V**, compute attention weights `softmax(QKᵀ / √d_k)`, then weighted sum over **V**.  
   - **Why**: Lets the model focus on relevant tokens anywhere in the sequence; scaling by √d_k stabilizes gradients.

3. **Multi‑Head Attention (MHA)**  
   - **What**: Project inputs into multiple subspaces (heads), apply attention per head, then concatenate and project.  
   - **Why**: Multiple “views” capture different relationships (e.g., syntax vs. long‑range semantics). Improves modeling capacity without making individual heads too large.

4. **Position‑wise Feed‑Forward Networks (FFN)**  
   - **What**: A two‑layer MLP applied identically to each sequence position: `FFN(x) = max(0, xW1 + b1)W2 + b2` (ReLU in the paper).  
   - **Why**: Adds non‑linearity and channel‑wise mixing after attention’s token‑to‑token mixing.

5. **Residual Connections + Layer Normalization**  
   - **What**: Each sublayer is wrapped as `LayerNorm(x + Sublayer(x))`.  
   - **Why**: Eases optimization, stabilizes training, and enables deeper stacks.

6. **Encoder–Decoder Stacking (full Transformer)**  
   - **What**: Paper defines an **encoder** (N identical layers) and a **decoder** (N identical layers). Decoder uses **masked self‑attention** (prevents looking ahead) plus **cross‑attention** to encoder outputs.  
   - **Why**: For sequence‑to‑sequence tasks like translation, the decoder conditions on the encoded source sequence and generates targets autoregressively.

> **Note**: For **BERT**, we only need the **encoder** stack (no decoder).

### 1.2. Training Procedure Details (from the paper)

- **Initialization & Dimensions**: Model dimension `d_model`, head count `h`, key dimension `d_k = d_v = d_model/h`.  
- **Regularization**: Dropout (e.g., 0.1) after attention, after FFN, and on embeddings; **label smoothing** for classification over next tokens in translation.  
- **Optimizer & LR Schedule**: Adam with β₁=0.9, β₂=0.98, ε=1e‑9; the **Noam** learning‑rate schedule with warm‑up steps `warmup_steps` and `lr ∝ d_model^{-0.5} * min(step^{-0.5}, step*warmup^{-1.5})`.  
- **Batching by length**: Efficient batching groups similar sequence lengths to reduce padding.  
- **Decoding**: Beam search for generation (not needed for BERT).

### 1.3. Why Each Element Matters (Encoder View)

- **Attention** enables **global** token interactions in O(n²) time, replacing RNN recurrence and CNN locality limits.  
- **Multi‑Head** gives **diverse relational features**.  
- **Positional encoding** is **mandatory** for order.  
- **Residual + LayerNorm** makes deep training feasible/stable.  
- **FFN** provides per‑token non‑linear transformation for expressivity.  
- **Noam schedule** is a robust default for training Transformers from scratch.

### 1.4. What to Implement in This Case (Mapped to the challenge)

- A **stack of N encoder layers**: {MHA → Add&Norm → FFN → Add&Norm}.  
- **Token embeddings** + **(sinusoidal or learned) positional embeddings**.  
- **Masking** support (e.g., padding mask).  
- **Dropout**, **LayerNorm**, and **residuals**.  
- A **classifier head** (added later for fine‑tuning tasks).  
- Optimizer with a **warm‑up + decay** schedule (Noam or AdamW+linear warm‑up).

---

## 2) BERT (Encoder‑only, Pretraining + Fine‑Tuning)

### 2.1. Problem Reformulation

- **What**: Instead of seq‑to‑seq generation, BERT is an **encoder‑only** model trained with **self‑supervised objectives** on large unlabeled text and then **fine‑tuned** for downstream tasks.  
- **Why**: Produces a **bidirectional** language representation (full left+right context), which transfer‑learns well to many tasks (classification, QA, NER).

### 2.2. Input Representation

1. **WordPiece Tokenization** (subwords) with a fixed **vocabulary** (e.g., ~30k).  
2. **Three Embeddings added element‑wise**:  
   - **Token embeddings** (lookup),  
   - **Segment (token type) embeddings** (distinguish sentence A vs. B),  
   - **Position embeddings** (learned in BERT).  
3. **Special tokens**:  
   - **[CLS]** at position 0 for sequence‑level classification output,  
   - **[SEP]** to separate segments or mark end‑of‑sequence,  
   - **[PAD]** for padding to a fixed length.

**Why**: Consistent, compact tokenization; segment IDs enable tasks that use sentence pairs; [CLS] provides a canonical pooled representation for classification heads.

### 2.3. Pretraining Objectives

1. **Masked Language Modeling (MLM)**  
   - **Procedure**: Randomly select **15%** of tokens; of those, replace  
     - **80%** with **[MASK]**,  
     - **10%** with a **random** token,  
     - **10%** **unchanged**, but still predict it.  
   - **Target**: Predict the original token at masked positions.  
   - **Why**: Forces the encoder to build **deep bidirectional context** representations (vs. left‑to‑right).

2. **Next Sentence Prediction (NSP)** (as in original BERT)  
   - **Procedure**: Build training pairs (A, B). With **50%**, B is the true next sentence; with **50%**, B is a random sentence from the corpus. Add a **binary classifier** on **[CLS]** to predict “IsNext vs. NotNext.”  
   - **Why**: Trains awareness of inter‑sentence coherence and discourse relationships. *(Note: Later works often replace NSP with alternative sentence‑order tasks or drop it.)*

### 2.4. Pretraining Data & Schedule (from the paper)

- **Corpora**: English **BooksCorpus** + **Wikipedia** (cleaned).  
- **Sequence lengths**: Train first with **shorter max length** (e.g., 128), then continue with **longer** (e.g., 512) to learn long‑range context cost‑effectively.  
- **Optimization**: Adam with weight decay (**AdamW‑style**), learning‑rate warm‑up, dropout 0.1.  
- **Model sizes**:  
  - **BERT\_BASE**: 12 layers, 768 hidden dim, 12 heads.  
  - **BERT\_LARGE**: 24 layers, 1024 hidden dim, 16 heads.  
- **Checkpoints**: Save periodically; evaluate MLM/NSP losses; monitor training curves.

### 2.5. Fine‑Tuning Procedure

1. **Task head** on top of **[CLS]** (classification) or **token‑level head** (sequence labeling) or **span‑extraction head** (QA).  
2. **Initialize** with the pretrained encoder weights; randomly initialize the task head.  
3. **Jointly train** the entire stack (usually small LR) on labeled data for a few epochs.  
4. **Why**: Transfers general language understanding to specific tasks, typically yielding strong results even with modest task data.

### 2.6. Why Each Step Matters (BERT View)

- **WordPiece** balances OOV robustness with vocabulary size.  
- **[CLS]/[SEP]/segment IDs** unify many tasks under one input format.  
- **MLM** creates **bidirectional** contextual learning without needing labels.  
- **NSP** (original) encourages sentence‑level understanding; useful for pair tasks (NLI, QA) in the initial design.  
- **Two‑stage max‑length** training is a **compute‑efficient** way to teach long‑context handling.  
- **Fine‑tuning** unlocks downstream performance with minimal architecture changes.

### 2.7. What to Implement in This Case (Mapped to the challenge)

- **Encoder‑only stack** (from the Transformer) with: embeddings (+segment IDs), N×{MHA, FFN, Add&Norm}.  
- **MLM** data‑pipe:  
  - Build the 15% mask set; apply 80/10/10 replacement rule; compute cross‑entropy loss on masked positions only.  
  - Use padding & attention masks; optionally dynamic masking per step.  
- **NSP** (if following the paper precisely):  
  - Construct sentence pairs A/B with 50% true pairs and 50% random pairs; add a 2‑way classifier on [CLS].  
- **Optimization**: AdamW with LR warm‑up and decay; dropout 0.1; gradient clipping if needed.  
- **Efficiency simplifications (encouraged by the case)**: smaller vocab, fewer layers/heads, smaller hidden size, smaller corpora, shorter max length.  
- **Logging**: Track MLM loss, NSP accuracy (if used), LR, grad norms; save checkpoints.  
- **Fine‑tuning**: Add a simple task head (e.g., sentiment classification). Freeze‑thaw or full‑model training with lower LR; early stopping on validation.

---

## 3) How the Two Papers Fit Together

- **Transformer (Vaswani et al.)** provides the **building blocks** (multi‑head self‑attention, FFN, residual+LayerNorm, embeddings, positional information, LR schedule).  
- **BERT (Devlin et al.)** defines **how to train** an **encoder‑only** stack **self‑supervised** (MLM + NSP) and then **fine‑tune** it for tasks.  
- In your case: implement the **encoder architecture** per the Transformer and follow **BERT’s pretraining/fine‑tuning** pipeline, scaled down to fit compute.


---

## 4) Why These Procedures Are Important (Executive Summary)

- The **Transformer** replaces recurrence with **self‑attention**, enabling efficient, parallel modeling of **global dependencies**—the foundation of modern LLMs.  
- **BERT’s pretraining** shows how to turn unlabeled text into a **general‑purpose, bidirectional language encoder**, which—after **fine‑tuning**—achieves strong performance on many tasks with minimal task‑specific engineering.  
- Together, they define both the **architecture** and the **training recipe** you need to build a compact BERT model from scratch for this challenge.