"""SMOKE only: a character tokenizer and a tiny random model, no downloads. Its numbers mean nothing.

SPDX-License-Identifier: GPL-3.0-or-later
"""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

STOP = "<|im_end|>"


class Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 128 for c in text]}

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return msgs[0]["content"][-40:] + msgs[0]["content"][:24]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i < 128)

    def convert_tokens_to_ids(self, word):
        return 128 if word == STOP else ord(word[0])


def model():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=129, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
