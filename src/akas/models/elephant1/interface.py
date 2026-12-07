"""Elephant-1 decision interface over the checkpoint's ``slot_lm`` readout.

Elephant-1 is not served as a next-token LLM. A request is rendered into a
shared state prefix and a question suffix; the model's answer-slot letters
are read from the LM head at the suffix's answer position. This module
provides the ``noul``, ``choice`` and ``score`` question types used by the
checkpoint, without importing the upstream OneJev runtime.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NOT_ONE_TOKEN = {
    "BQ",
    "BZ",
    "CJ",
    "CQ",
    "CZ",
    "DQ",
    "DZ",
    "EJ",
    "EY",
    "FJ",
    "FQ",
    "FV",
    "FZ",
    "GJ",
    "GK",
    "GQ",
    "GZ",
    "HJ",
    "IY",
    "JF",
    "JG",
    "JH",
    "JL",
    "JN",
    "JQ",
}
SLOT_LABELS = tuple(
    list(LETTERS)
    + [a + b for a in LETTERS for b in LETTERS if a + b not in _NOT_ONE_TOKEN][
        : 256 - len(LETTERS)
    ]
)
MAX_SLOTS = len(SLOT_LABELS)

_SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
_NOUL_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
_NOUL_TRUE = "the statement is true / the answer is yes"
_NOUL_FALSE = "the statement is false / the answer is no"


def slot_token_ids(tokenizer):
    """Resolve the checkpoint's 256 answer-slot tokens as one token each."""
    import numpy as np

    ids = []
    for label in SLOT_LABELS:
        encoded = tokenizer.encode(label, add_bos=False)
        if len(encoded) != 1 or tokenizer.decode(encoded) != label:
            raise ValueError(f"answer slot {label!r} is not a single round-trip token")
        ids.append(int(encoded[0]))
    if len(set(ids)) != len(ids):
        raise ValueError("answer slot tokens collide")
    return np.asarray(ids, dtype=np.int32)


def _entry(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, indent=2)


def _state_text(state):
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=2)


def _option_lines(names, descriptions):
    lines = []
    for letter, name, description in zip(SLOT_LABELS, names, descriptions):
        text = _entry(description)
        if name is None or (not name and text):
            lines.append(f"{letter}. {text}")
        elif text:
            lines.append(f"{letter}. {name}: {text}")
        else:
            lines.append(f"{letter}. {name}")
    return lines


@dataclass(frozen=True)
class RenderedQuestion:
    qid: str
    kind: str
    labels: tuple[str, ...]
    descriptions: tuple[object, ...]
    suffix: str

    @property
    def n_slots(self):
        return len(self.labels)


def render_question(qid, question):
    """Render a noul, choice or score question into Elephant-1's suffix."""
    if not isinstance(question, dict):
        raise TypeError("question must be a mapping")
    kind = question.get("type")
    if kind == "noul":
        instructions = _entry(question.get("instructions")) or _NOUL_INSTRUCTIONS
        criteria = question.get("criteria")
        true = (
            _entry(criteria.get("true"))
            if isinstance(criteria, dict) and criteria.get("true") is not None
            else _NOUL_TRUE
        )
        false = (
            _entry(criteria.get("false"))
            if isinstance(criteria, dict) and criteria.get("false") is not None
            else _NOUL_FALSE
        )
        labels = ("yes", "no")
        names = ("yes", "no")
        descriptions = (true, false)
        header = "Question:"
    elif kind == "choice":
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("choice question needs named criteria")
        if len(criteria) > MAX_SLOTS:
            raise ValueError("choice question exceeds the answer slots")
        instructions = (
            _entry(question.get("instructions")) or "Which option applies to the state?"
        )
        labels = tuple(str(name) for name in criteria)
        names = labels
        descriptions = tuple(criteria[name] for name in criteria)
        header = "Question:"
    elif kind == "score":
        criteria = question.get("criteria")
        if not isinstance(criteria, (list, tuple)) or not criteria:
            raise ValueError("score question needs ordered criteria")
        if len(criteria) > 10:
            raise ValueError("score question exceeds ten levels")
        instructions = (
            _entry(question.get("instructions")) or "Which level describes the state?"
        )
        labels = tuple(str(i) for i in range(len(criteria)))
        names = tuple(f"level {i}" for i in range(len(criteria)))
        descriptions = tuple(criteria)
        header = "Rate the state:"
    else:
        raise ValueError(f"unsupported Elephant-1 question type {kind!r}")
    lines = _option_lines(names, descriptions)
    answer = (
        (
            "Answer with one letter: "
            if len(labels) <= len(LETTERS)
            else "Answer with one label: "
        )
        + ", ".join(SLOT_LABELS[: len(labels)])
        + "."
    )
    suffix = (
        f"{header} {instructions}\n\nOptions:\n" + "\n".join(lines) + "\n\n" + answer
    )
    return RenderedQuestion(str(qid), kind, labels, descriptions, suffix)


def _softmax(values):
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    values = values - np.max(values)
    exp = np.exp(values)
    return exp / np.sum(exp)


def _choice_confidence(probabilities):
    if len(probabilities) == 1:
        return 1.0
    uniform = 1.0 / len(probabilities)
    return (max(probabilities) - uniform) / (1.0 - uniform)


def _score_confidence(probabilities):
    if len(probabilities) == 1:
        return 1.0
    mode = max(range(len(probabilities)), key=probabilities.__getitem__)
    distance = sum(p * abs(i - mode) for i, p in enumerate(probabilities))
    center = (len(probabilities) - 1) / 2
    uniform_mad = sum(abs(i - center) for i in range(len(probabilities))) / len(
        probabilities
    )
    return max(0.0, 1.0 - distance / uniform_mad)


def _rounded(value):
    return float(round(float(value), 6))


class Elephant1Decision:
    """Run noul/choice/score questions against a compiled Elephant-1 program.

    Each question uses a state-prefix forward followed by a suffix forward.
    The prefix is block-bidirectional only within itself; the suffix attends
    to the prefix and is block-bidirectional within itself. No token is ever
    sampled.
    """

    def __init__(self, executor, *, tokenizer=None, owned_device=None):
        self.executor = executor
        self.tokenizer = tokenizer or executor.checkpoint.tokenizer
        self._template = None
        self.slot_ids = slot_token_ids(self.tokenizer)
        self._owned_device = owned_device
        chunks = {
            int(row["chunk"])
            for row in getattr(executor, "program", {}).get("phases", ())
            if row.get("phase") == "prefill"
        }
        if not chunks:
            raise ValueError("Elephant-1 decision program has no prefill phase")
        if (
            getattr(executor, "program", {})
            .get("model_options", {})
            .get("multimodal", False)
        ):
            raise ValueError(
                "Elephant1Decision currently serves text-only bundles; "
                "the multimodal program exposes slot_logits directly"
            )
        self.chunks = tuple(sorted(chunks))

    @classmethod
    def from_executor(cls, executor, *, tokenizer=None):
        return cls(executor, tokenizer=tokenizer)

    def close(self):
        self.executor.close()
        device = getattr(self, "_owned_device", None)
        if device is not None:
            device.__exit__(None, None, None)
            self._owned_device = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _chunk(self, tokens):
        for chunk in self.chunks:
            if chunk >= tokens:
                return chunk
        raise ValueError(
            f"{tokens} tokens exceed the compiled Elephant-1 decision chunks {self.chunks}"
        )

    def _prompt(self, state, suffix):
        if self._template is None:
            import jinja2

            directory = Path(self.executor.checkpoint.directory)
            path = directory / "chat_template.jinja"
            if path.is_file():
                source = path.read_text()
            else:
                source = json.loads((directory / "tokenizer_config.json").read_text())[
                    "chat_template"
                ]

            def raise_exception(message):
                raise ValueError(message)

            environment = jinja2.Environment()
            environment.globals["raise_exception"] = raise_exception
            self._template = environment.from_string(source)
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<state>\n{_state_text(state)}\n</state>\n\n{suffix}",
            },
        ]
        return self._template.render(
            messages=messages,
            add_generation_prompt=True,
            enable_thinking=False,
            add_vision_id=False,
            tools=None,
        )

    def _encode(self, text):
        return list(self.tokenizer.encode(text, add_bos=False, parse_special=True))

    def _prefix_suffix(self, state, rendered):
        full = [self._encode(self._prompt(state, item.suffix)) for item in rendered]
        marker = self._prompt(state, "QEV_PREFIX_MARK")
        cut = marker.index("QEV_PREFIX_MARK")
        prefix = self._encode(marker[:cut])
        count = len(prefix)
        while count > 0 and not all(ids[:count] == prefix[:count] for ids in full):
            count -= 1
        if count == 0:
            raise ValueError("could not align the Elephant-1 state prefix")
        return prefix[:count], [ids[count:] for ids in full]

    def _run(self, prefix, suffix):
        if not suffix:
            raise ValueError("Elephant-1 question has an empty suffix")
        return self._run_suffixes(prefix, [suffix])[0]

    def _snapshot(self, slot):
        states = getattr(self.executor.batches, "states", {})
        return {name: value.to_numpy()[slot].copy() for name, value in states.items()}

    def _restore(self, slot, state):
        from akas.memory.transfer import write

        states = getattr(self.executor.batches, "states", {})
        for name, values in state.items():
            buffer = states[name]
            write(
                self.executor.device,
                buffer.view((1, *buffer.shape[1:])),
                values[None],
            )

    def _run_suffixes(self, prefix, suffixes):
        """Share one state-prefix forward, then fork its state per suffix."""
        if not suffixes or any(not suffix for suffix in suffixes):
            raise ValueError("Elephant-1 question has an empty suffix")
        prefix_chunk = self._chunk(len(prefix))
        slot = self.executor.admit()
        try:
            self.executor.prefill([slot], [prefix], chunk=prefix_chunk)
            state = self._snapshot(slot)
        finally:
            self.executor.release(slot)
        results = []
        for suffix in suffixes:
            suffix_chunk = self._chunk(len(suffix))
            slot = self.executor.admit()
            try:
                self._restore(slot, state)
                self.executor.positions[slot] = len(prefix)
                results.append(
                    self.executor.prefill([slot], [suffix], chunk=suffix_chunk)[0]
                )
            finally:
                self.executor.release(slot)
        return results

    def _probabilities(self, state, rendered):
        prefix, suffixes = self._prefix_suffix(state, [rendered])
        logits = self._run(prefix, suffixes[0])
        return _softmax(logits[: rendered.n_slots])

    def noul(self, state, instructions=None, *, criteria=None):
        question = {"type": "noul", "instructions": instructions}
        if criteria is not None:
            question["criteria"] = criteria
        rendered = render_question("q", question)
        probabilities = self._probabilities(state, rendered)
        return _rounded(probabilities[0])

    def choice(self, state, criteria, instructions=None):
        question = {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
        rendered = render_question("q", question)
        probabilities = self._probabilities(state, rendered)
        names = list(criteria)
        best = max(range(len(names)), key=probabilities.__getitem__)
        return {
            "type": "choice",
            "choice": names[best],
            "probabilities": {
                name: _rounded(probabilities[i]) for i, name in enumerate(names)
            },
            "confidence": _rounded(_choice_confidence(probabilities)),
        }

    def score(self, state, criteria, instructions=None):
        question = {
            "type": "score",
            "instructions": instructions,
            "criteria": list(criteria),
        }
        rendered = render_question("q", question)
        probabilities = self._probabilities(state, rendered)
        expected = sum(i * p for i, p in enumerate(probabilities))
        return {
            "type": "score",
            "score": _rounded(expected),
            "legend": {str(i): level for i, level in enumerate(criteria)},
            "probabilities": {
                str(i): _rounded(probabilities[i]) for i in range(len(probabilities))
            },
            "confidence": _rounded(_score_confidence(probabilities)),
        }

    def decide(self, state, questions):
        """Answer a mapping of question IDs using one shared state prefix.

        This implementation evaluates each suffix independently; it preserves
        the model's non-autoregressive decision semantics, not a token stream.
        """
        if not isinstance(questions, dict) or not questions:
            raise ValueError("at least one question is required")
        rendered = [
            render_question(qid, question) for qid, question in questions.items()
        ]
        prefix, suffixes = self._prefix_suffix(state, rendered)
        answers = {}
        total = len(prefix)
        all_logits = self._run_suffixes(prefix, suffixes)
        for item, suffix, logits in zip(rendered, suffixes, all_logits):
            probabilities = _softmax(logits[: item.n_slots])
            total += len(suffix)
            if item.kind == "noul":
                answers[item.qid] = {
                    "type": "noul",
                    "noul": _rounded(probabilities[0]),
                }
            elif item.kind == "choice":
                names = list(item.labels)
                best = max(range(len(names)), key=probabilities.__getitem__)
                answers[item.qid] = {
                    "type": "choice",
                    "choice": names[best],
                    "probabilities": {
                        name: _rounded(probabilities[i]) for i, name in enumerate(names)
                    },
                    "confidence": _rounded(_choice_confidence(probabilities)),
                }
            else:
                answers[item.qid] = {
                    "type": "score",
                    "score": _rounded(sum(i * p for i, p in enumerate(probabilities))),
                    "legend": {
                        str(i): level for i, level in enumerate(item.descriptions)
                    },
                    "probabilities": {
                        str(i): _rounded(probabilities[i])
                        for i in range(len(probabilities))
                    },
                    "confidence": _rounded(_score_confidence(probabilities)),
                }
        return {
            "answers": answers,
            "usage": {"input_tokens": total, "output_tokens": len(questions)},
        }


__all__ = [
    "Elephant1Decision",
    "RenderedQuestion",
    "SLOT_LABELS",
    "MAX_SLOTS",
    "render_question",
    "slot_token_ids",
]
