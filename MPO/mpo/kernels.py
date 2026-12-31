"""Token-level operations shared by the benchmark trainers."""

import torch
import torch.nn.functional as F


class FullVocabKL(torch.autograd.Function):
    """Forward KL and its analytic noisy-logit gradient, chunked over tokens."""

    @staticmethod
    def forward(ctx, clean, noisy):
        grad = torch.empty_like(noisy)
        total = torch.zeros((), device=noisy.device, dtype=torch.float64)
        for i in range(0, len(clean), 64):
            block = slice(i, i + 64)
            p_log = F.log_softmax(clean[block], dim=-1, dtype=torch.float32)
            q_log = F.log_softmax(noisy[block], dim=-1, dtype=torch.float32)
            p = p_log.exp()
            total += (p * (p_log - q_log)).sum(dtype=torch.float64)
            grad[block] = (q_log.exp() - p) / len(clean)
        ctx.save_for_backward(grad)
        return (total / len(clean)).float()

    @staticmethod
    def backward(ctx, scale):
        (grad,) = ctx.saved_tensors
        return None, grad * scale


def screen(clean, noisy):
    return FullVocabKL.apply(clean.detach(), noisy)


def response_logits_batch(model, prefix, ids_batch, pad_token_id):
    lengths = [len(ids) for ids in ids_batch]
    max_response = max(lengths)
    prefix_length = prefix.shape[1]
    input_ids = torch.full(
        (len(ids_batch), prefix_length + max_response),
        pad_token_id,
        dtype=prefix.dtype,
        device=prefix.device,
    )
    attention_mask = torch.zeros_like(input_ids)
    input_ids[:, :prefix_length] = prefix
    attention_mask[:, :prefix_length] = 1
    for index, (ids, length) in enumerate(zip(ids_batch, lengths, strict=True)):
        input_ids[index, prefix_length : prefix_length + length] = ids
        attention_mask[index, prefix_length : prefix_length + length] = 1
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=max_response + 1,
    ).logits
    return [logits[index, :length] for index, length in enumerate(lengths)]


def add_gradients(buffer, params, loss, scale):
    start = 0
    for param, grad in zip(params, torch.autograd.grad(loss * scale, params), strict=True):
        end = start + param.numel()
        buffer[start:end].add_(grad.reshape(-1))
        start = end
