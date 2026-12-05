"""Inkling single-user chat formatting shared by checkpoint readers."""

from akas.text.tokenizer import Tokenizer


class InklingTokenizer(Tokenizer):
    """Format a single user message with the checkpoint's default effort."""

    def chat(self, text):
        prefix = (
            "<|message_system|><|content_text|>Thinking effort level: 0.9"
            "<|end_message|><|message_user|><|content_text|>"
        )
        return (
            self.encode(prefix, add_bos=False, parse_special=True)
            + self.encode(text, add_bos=False)
            + self.encode("<|end_message|>", add_bos=False, parse_special=True)
        )
