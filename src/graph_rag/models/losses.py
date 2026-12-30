import torch


def multi_positive_info_nce(logits: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    """
    InfoNCE with any number of positives per row:
        loss_i = -log( sum_{j in P_i} exp(s_ij) / sum_j exp(s_ij) )

    Every document that is relevant to a query counts as a positive, so other gold
    documents in the batch are never pushed away as negatives. Set logits of padded
    columns to -inf before calling. Rows without positives are ignored.
    """
    positive_mask = positive_mask.bool()
    valid = positive_mask.any(dim=1)
    if not valid.any():
        return logits.sum() * 0.0
    log_denominator = torch.logsumexp(logits, dim=1)
    log_numerator = torch.logsumexp(logits.masked_fill(~positive_mask, float("-inf")), dim=1)
    return (log_denominator - log_numerator)[valid].mean()


def per_positive_softmax(scores: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    """
    Each positive competes with the row's negatives on its own:
        loss_i = mean_{j in P_i} -log( exp(s_ij) / (exp(s_ij) + sum_{n not in P_i} exp(s_in)) )

    `multi_positive_info_nce` is satisfied by one high-scoring positive; this one keeps
    pushing until all of them are above the negatives, and positives never compete with
    each other. Padding must score -inf. Rows without positives are ignored.
    """
    positive_mask = positive_mask.bool()
    valid = positive_mask.any(dim=1)
    if not valid.any():
        return scores.masked_fill(torch.isinf(scores), 0.0).sum() * 0.0
    scores, positive_mask = scores[valid], positive_mask[valid]
    floor = torch.finfo(scores.dtype).min / 4
    scores = scores.clamp(min=floor)
    negatives = scores.masked_fill(positive_mask, floor).logsumexp(dim=1, keepdim=True)
    losses = torch.nn.functional.softplus(negatives - scores).masked_fill(~positive_mask, 0.0)
    return (losses.sum(dim=1) / positive_mask.sum(dim=1)).mean()
