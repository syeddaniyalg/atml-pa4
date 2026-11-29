import torch
import torch.nn.functional as F


@torch.no_grad()
def hidden_states(model, input_ids, attention_mask=None):
    return model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state


@torch.no_grad()
def token_logprobs(model, input_ids, attention_mask=None, chunk=256):
    h = hidden_states(model, input_ids, attention_mask)
    B, T = input_ids.shape
    out = torch.zeros(B, T, device=input_ids.device, dtype=torch.float32)
    for s in range(0, T - 1, chunk):
        e = min(T - 1, s + chunk)
        logits = model.lm_head(h[:, s:e]).float()
        lp = F.log_softmax(logits, dim=-1)
        out[:, s + 1:e + 1] = lp.gather(-1, input_ids[:, s + 1:e + 1, None]).squeeze(-1)
    return out


@torch.no_grad()
def logprobs_at(model, input_ids, positions, temperature=1.0):
    h = hidden_states(model, input_ids)
    logits = model.lm_head(h[0, positions]).float() / temperature
    return F.log_softmax(logits, dim=-1)


def pad_batch(seqs, pad_id, dev):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return ids.to(dev), mask.to(dev)
