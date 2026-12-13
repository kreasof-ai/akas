"""Path-compressed exact token index, independent of checkpoint residency."""

import numpy as np


def _tokens(values):
    values = np.asarray(values, dtype=np.int32)
    if values.ndim != 1:
        raise ValueError("expected a token vector")
    return values


class _Node:
    __slots__ = ("parent", "edge", "children", "keys")

    def __init__(self, parent, edge):
        self.parent = parent
        self.edge = edge
        self.children = {}
        self.keys = set()
        if parent is not None:
            parent.children[int(edge[0])] = self


class PrefixIndex:
    """One node per branch or restorable boundary, not per token.

    Own the labels: retaining views into mmap-backed token vectors would pin
    evicted files. The reverse map holds only terminal nodes.
    """

    def __init__(self):
        self.root = _Node(None, None)
        self._terminals = {}

    def add(self, tokens, key):
        tokens = _tokens(tokens)
        self.discard(key)
        node = self.root
        while len(tokens):
            child = node.children.get(int(tokens[0]))
            if child is None:
                node = _Node(node, tokens.copy())
                break
            edge = child.edge
            n = min(len(edge), len(tokens))
            if not np.array_equal(edge[:n], tokens[:n]):
                n = int(np.argmax(edge[:n] != tokens[:n]))
            if n < len(edge):
                node = _Node(node, edge[:n].copy())
                child.parent = node
                child.edge = edge[n:].copy()
                node.children[int(edge[n])] = child
            else:
                node = child
            tokens = tokens[n:]
        node.keys.add(key)
        self._terminals[key] = node

    def remove(self, tokens, key):
        if any(n == len(tokens) and k == key for n, k in self.entries(tokens)):
            self.discard(key)

    def discard(self, key):
        node = self._terminals.pop(key, None)
        if node is None:
            return
        node.keys.remove(key)
        while node.parent is not None and not node.keys and len(node.children) < 2:
            parent = node.parent
            first = int(node.edge[0])
            if node.children:
                child = next(iter(node.children.values()))
                child.edge = np.concatenate((node.edge, child.edge))
                child.parent = parent
                parent.children[first] = child
                break
            del parent.children[first]
            node = parent

    def entries(self, tokens, *, accept=None):
        """Yield every exact, complete prefix in increasing length order."""
        tokens = _tokens(tokens)
        node = self.root
        length = 0
        while True:
            for key in tuple(node.keys):
                if accept is None or accept(key):
                    yield length, key
            if length == len(tokens):
                return
            node = node.children.get(int(tokens[length]))
            if node is None:
                return
            end = length + len(node.edge)
            if not np.array_equal(node.edge, tokens[length:end]):
                return
            length = end

    def deepest(self, tokens, *, accept=None):
        length, keys = 0, []
        for n, key in self.entries(tokens, accept=accept):
            if n != length:
                length, keys = n, []
            keys.append(key)
        return length, tuple(keys)

    def longest(self, tokens, *, accept=None):
        _, keys = self.deepest(tokens, accept=accept)
        return keys[0] if keys else None

    def __len__(self):
        return len(self._terminals)

    def __contains__(self, key):
        return key in self._terminals
