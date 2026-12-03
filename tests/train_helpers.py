"""Shared helpers of the training tests: a character tokenizer that knows the template's special tokens."""

from tokenizers import Regex, Tokenizer, models, pre_tokenizers

SPECIALS = ['<bos>', '<|turn>', '<turn|>', '<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>',
            '<|tool_response>', '<tool_response|>', '<|"|>', '<|think|>', '<|tool>', '<tool|>']


def char_tokenizer(text: str) -> Tokenizer:
    """One token per character of TEXT (plus ASCII), and one per special token, with offsets like the real one."""
    chars = sorted(set(text) | {chr(c) for c in range(32, 127)} | {'\n', '\r'})
    tok = Tokenizer(models.WordLevel({c: i for i, c in enumerate(['[UNK]'] + chars)}, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex('.|\n|\r'), behavior='isolated')
    tok.add_special_tokens(SPECIALS)
    return tok
