
import torch.nn.functional as F
import torch.nn as nn
from .embeddings import BertEmbeddings
from .encoder import TransformerEncoder

class BertForPreTraining(nn.Module):
    """
    Encoder-only BERT with MLM + NSP heads.
    Returns logits and, if labels provided, the total loss and component losses.
    """
    def __init__(self, vocab_size, d_model=256, num_layers=4, num_heads=4, d_ff=1024, max_len=512, type_vocab_size=2, pad_idx=0, dropout=0.1):
        super().__init__()
        self.embeddings = BertEmbeddings(vocab_size, d_model, max_len, type_vocab_size, dropout, pad_idx)
        self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff, dropout)
        from .heads import MLMHead, NSPHead
        self.mlm = MLMHead(d_model, vocab_size)
        self.nsp = NSPHead(d_model)

    def forward(self, input_ids, token_type_ids, attention_mask, labels_mlm=None, labels_nsp=None):
        # Convert (B,T) -> (B,1,1,T) where 1=keep,0=mask for attention broadcast
        extended_mask = attention_mask[:, None, None, :]

        x = self.embeddings(input_ids, token_type_ids)
        x = self.encoder(x, attn_mask=extended_mask)

        cls_hidden = x[:, 0, :]
        logits_mlm = self.mlm(x)
        logits_nsp = self.nsp(cls_hidden)

        losses = {}
        if labels_mlm is not None:
            losses["mlm"] = F.cross_entropy(
                logits_mlm.view(-1, logits_mlm.size(-1)),
                labels_mlm.view(-1),
                ignore_index=-100
            )
        if labels_nsp is not None:
            losses["nsp"] = F.cross_entropy(logits_nsp, labels_nsp)

        if losses:
            total = sum(losses.values())
            return logits_mlm, logits_nsp, total, losses
        return logits_mlm, logits_nsp
