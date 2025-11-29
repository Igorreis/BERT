
import torch

def apply_mlm_mask(input_ids, mask_token_id, vocab_size, mlm_prob=0.15, mask_prob=0.8, random_prob=0.1, pad_id=0):
    """
    Create MLM targets using BERT's 15% scheme:
      - Of selected positions (15%):
        80% -> replace with [MASK]
        10% -> replace with a random token
        10% -> keep original
    Non-selected positions receive label = -100 and are ignored by CrossEntropy.
    The function is pad-aware: PAD tokens are never selected as MLM targets.
    """
    input_ids = input_ids.clone()
    labels = torch.full_like(input_ids, -100)

    probability_matrix = torch.full(input_ids.shape, mlm_prob, device=input_ids.device)
    special_tokens_mask = (input_ids == pad_id)  # never mask PAD
    probability_matrix.masked_fill_(special_tokens_mask, 0.0)

    masked_indices = torch.bernoulli(probability_matrix).bool()
    labels[masked_indices] = input_ids[masked_indices]

    # 80% -> [MASK]
    indices_replaced = torch.bernoulli(torch.full(input_ids.shape, mask_prob, device=input_ids.device)).bool() & masked_indices
    input_ids[indices_replaced] = mask_token_id

    # 10% -> random
    random_pool = 1.0 - mask_prob
    prob_random = 0.0 if random_pool <= 0 else (random_prob / random_pool)
    indices_random = torch.bernoulli(torch.full(input_ids.shape, prob_random, device=input_ids.device)).bool()
    indices_random = indices_random & masked_indices & (~indices_replaced)
    random_tokens = torch.randint(low=0, high=vocab_size, size=input_ids.shape, device=input_ids.device)
    input_ids[indices_random] = random_tokens[indices_random]

    # remaining 10% stay unchanged
    return input_ids, labels
