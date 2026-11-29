import hashlib
import random

import torch

from .paths import out_dir

CHAT_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}"
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
WORDS = (
    "the a of to and in is was for on with as by at from it that this be are or an which code record value key "
    "answer question number date field total quantity name city year month day find report state shows each part "
    "solve step final math problem train apple box price cost sum add more less than left right story person"
).split()


def corpus(n=3000, seed=0):
    r = random.Random(seed)
    lines = []
    for _ in range(n):
        toks = [r.choice(WORDS) for _ in range(r.randint(4, 14))]
        toks.insert(r.randint(0, len(toks)), str(r.randint(0, 99999)))
        lines.append(" ".join(toks) + r.choice([".", "?", "!", ":", ","]))
    return lines


def tokenizer():
    from transformers import PreTrainedTokenizerFast
    path = out_dir("smoke_models", "tokenizer")
    if (path / "tokenizer.json").exists():
        return PreTrainedTokenizerFast.from_pretrained(str(path))
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus(), trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=SPECIALS[1:])
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(str(path))
    return PreTrainedTokenizerFast.from_pretrained(str(path))


def model_path(name):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    key = name.replace("/", "__")
    path = out_dir("smoke_models", key)
    if (path / "config.json").exists():
        return str(path)
    tok = tokenizer()
    small = "0.5B" in name
    cfg = Qwen2Config(
        vocab_size=768, hidden_size=256, intermediate_size=512, num_hidden_layers=2 if small else 3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192, tie_word_embeddings=True,
        rope_theta=10000.0, bos_token_id=None, eos_token_id=tok.convert_tokens_to_ids("<|endoftext|>"),
        use_sliding_window=False, torch_dtype="float16",
    )
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(cfg).to(torch.float16)
    model.save_pretrained(str(path))
    return str(path)
