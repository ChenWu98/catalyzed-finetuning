"""Memory-efficient masked cross-entropy."""

import torch


class _MaskedCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, mask, chunk_size):
        if logits.shape[:-1] != labels.shape or labels.shape != mask.shape or mask.sum().item() <= 0:
            raise ValueError("Cross-entropy requires matching shapes and supervised tokens")
        ctx.save_for_backward(logits, labels, mask)
        ctx.chunk_size = chunk_size
        scores = logits.reshape(-1, logits.shape[-1])
        targets, weights = labels.reshape(-1), mask.reshape(-1)
        total = logits.new_zeros((), dtype=torch.float32)
        for start in range(0, len(scores), chunk_size):
            end = start + chunk_size
            loss = torch.nn.functional.cross_entropy(
                scores[start:end].float(), targets[start:end], reduction="none"
            )
            total += (loss * weights[start:end]).sum()
        return total / weights.sum()

    @staticmethod
    def backward(ctx, grad_output):
        logits, labels, mask = ctx.saved_tensors
        scores = logits.reshape(-1, logits.shape[-1])
        targets, weights = labels.reshape(-1), mask.reshape(-1)
        grad = torch.empty_like(scores)
        for start in range(0, len(scores), ctx.chunk_size):
            end = min(start + ctx.chunk_size, len(scores))
            value = scores[start:end].float().softmax(-1)
            value[torch.arange(end - start, device=value.device), targets[start:end]] -= 1
            grad[start:end] = value * weights[start:end, None] * (grad_output / weights.sum())
        return grad.reshape_as(logits), None, None, None


def masked_cross_entropy(logits, labels, mask, chunk_size=128):
    """Exact masked mean cross-entropy without full-sequence FP32 logits.

    Recompute softmax in token chunks for the ordinary first derivative.
    The full vocabulary and every supervised token remain in the objective.
    """
    return _MaskedCrossEntropy.apply(logits, labels, mask, chunk_size)
