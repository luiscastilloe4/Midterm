"""Árbol radix (trie comprimido) de tokens con recorrido DFS determinista.

Cada arista guarda un tramo de tokens. El número total de tokens en las
aristas es el mínimo de tokens que cualquier orden tiene que recalcular
cuando la caché empieza vacía (SGLang, Teorema 3.1).
"""
import numpy as np


def lcp(a, b):
    """Largo del prefijo común más largo entre dos arreglos de tokens."""
    m = min(len(a), len(b))
    if m == 0:
        return 0
    diff = np.flatnonzero(a[:m] != b[:m])
    return int(diff[0]) if diff.size else m


class _Node:
    __slots__ = ("edge", "children", "ids")

    def __init__(self, edge):
        self.edge = edge      # tokens de la arista que llega a este nodo
        self.children = {}    # primer token de la arista hija -> hijo
        self.ids = []         # peticiones cuyo prompt termina en este nodo


class RadixTrie:
    """Trie comprimido. insert O(largo del prompt); DFS O(nodos)."""

    def __init__(self):
        self.root = _Node(np.empty(0, dtype=np.uint32))
        self.size = 0

    def insert(self, tokens, rid):
        node, i, n = self.root, 0, len(tokens)
        while True:
            if i == n:
                node.ids.append(rid)
                break
            child = node.children.get(int(tokens[i]))
            if child is None:
                leaf = _Node(tokens[i:])
                leaf.ids.append(rid)
                node.children[int(tokens[i])] = leaf
                break
            k = lcp(child.edge, tokens[i:])
            if k < len(child.edge):
                # Partir la arista: un nodo intermedio con el tramo común.
                mid = _Node(child.edge[:k])
                child.edge = child.edge[k:]
                mid.children[int(child.edge[0])] = child
                node.children[int(tokens[i])] = mid
                child = mid
            node, i = child, i + k
        self.size += 1

    def edge_tokens(self):
        """Suma de los largos de todas las aristas (recorrido iterativo)."""
        total, stack = 0, [self.root]
        while stack:
            node = stack.pop()
            total += len(node.edge)
            stack.extend(node.children.values())
        return total

    def node_count(self):
        count, stack = 0, [self.root]
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children.values())
        return count

    def dfs_order(self, cache=None):
        """Orden DFS en preorden, con los hijos ordenados por token.

        Si se da `cache` (el último prompt procesado), el recorrido entra
        primero por la rama que comparte más con la caché. Es iterativo
        con pila, así que no depende del límite de recursión de Python.
        """
        cache = np.empty(0, dtype=np.uint32) if cache is None else cache
        order = []
        stack = [(self.root, 0, True)]   # (nodo, profundidad, ¿sigue la caché?)
        while stack:
            node, depth, on_path = stack.pop()
            order.extend(sorted(node.ids))
            depth += len(node.edge)
            keys = sorted(node.children)
            first = None
            if on_path and depth < len(cache):
                nxt = int(cache[depth])
                if nxt in node.children:
                    keys.remove(nxt)
                    keys.insert(0, nxt)
                    child = node.children[nxt]
                    if lcp(child.edge, cache[depth:]) == len(child.edge):
                        first = nxt
            # Se apilan al revés para que el primero salga primero.
            for key in reversed(keys):
                stack.append((node.children[key], depth, key == first))
        return order
