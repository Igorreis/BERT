
import torch.nn as nn

class MLMHead(nn.Module):
    """Projects hidden states to vocabulary logits (for MLM)."""
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.act = nn.GELU()
        self.ln = nn.LayerNorm(d_model)
        self.decoder = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, hidden_states):
        x = self.dense(hidden_states)
        x = self.act(x)
        x = self.ln(x)
        logits = self.decoder(x)
        return logits

class NSPHead(nn.Module):
    """Binary classifier over the [CLS] representation: is_next / not_next."""
    def __init__(self, d_model):
        super().__init__()
        self.classifier = nn.Linear(d_model, 2)

    def forward(self, cls_hidden):
        return self.classifier(cls_hidden)
