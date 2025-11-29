
import torch
import torch.nn as nn

class BertEmbeddings(nn.Module):
    """
    BERT-style embeddings: token + absolute position + token-type (segment).
    """
    def __init__(self, vocab_size, d_model=256, max_len=512, type_vocab_size=2, dropout=0.1, pad_idx=0):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.position_embeddings = nn.Embedding(max_len, d_model)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, token_type_ids):
        B, T = input_ids.shape
        device = input_ids.device
        pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        w = self.word_embeddings(input_ids)
        p = self.position_embeddings(pos_ids)
        t = self.token_type_embeddings(token_type_ids)
        x = w + p + t
        x = self.ln(x)
        return self.dropout(x)
