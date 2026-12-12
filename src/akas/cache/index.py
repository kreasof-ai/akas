"""Exact token-prefix index with explicit tier ownership."""


class _Node:
    __slots__ = ("children", "keys")

    def __init__(self):
        self.children = {}
        self.keys = set()


class PrefixIndex:
    """Longest-prefix lookup over immutable token sequences.

    The index stores no payload bytes.  Callers own the lifecycle of keys and
    must remove them when their final tier copy is evicted.
    """

    def __init__(self):
        self.root = _Node()
        self._tokens = {}

    def add(self, tokens, key):
        tokens = tuple(int(token) for token in tokens)
        if key in self._tokens:
            if self._tokens[key] == tokens:
                return
            self.remove(self._tokens[key], key)
        node = self.root
        for token in tokens:
            node = node.children.setdefault(token, _Node())
        node.keys.add(key)
        self._tokens[key] = tokens

    def remove(self, tokens, key):
        tokens = tuple(int(token) for token in tokens)
        if self._tokens.get(key) != tokens:
            return
        node = self.root
        path = []
        for token in tokens:
            child = node.children.get(token)
            if child is None:
                return
            path.append((node, token, child))
            node = child
        node.keys.discard(key)
        del self._tokens[key]
        for parent, token, child in reversed(path):
            if child.keys or child.children:
                break
            del parent.children[token]

    def discard(self, key):
        tokens = self._tokens.get(key)
        if tokens is not None:
            self.remove(tokens, key)

    def entries(self, tokens, *, accept=None):
        """Yield ``(length, key)`` for every matching prefix."""
        node = self.root
        for length, token in enumerate(tokens, 1):
            node = node.children.get(int(token))
            if node is None:
                break
            for key in tuple(node.keys):
                if accept is None or accept(key):
                    yield length, key

    def deepest(self, tokens, *, accept=None):
        """Return ``(length, keys)`` for the deepest matching token prefix."""
        node = self.root
        found = (0, ())
        for length, token in enumerate(tokens, 1):
            node = node.children.get(int(token))
            if node is None:
                break
            matches = tuple(
                key for key in node.keys if accept is None or accept(key)
            )
            if matches:
                found = (length, matches)
        return found

    def longest(self, tokens, *, accept=None):
        """Return one deepest matching key, or ``None``."""
        _, keys = self.deepest(tokens, accept=accept)
        return keys[0] if keys else None

    def __len__(self):
        return len(self._tokens)

    def __contains__(self, key):
        return key in self._tokens