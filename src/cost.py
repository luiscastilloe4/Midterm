"""Modelo de costo: tokens recalculados y tiempo de servicio.

Sigue el modelo de cómputo de Dexter et al. (Definición 2, con c_attn = 0):
procesar un prompt cuesta su largo menos el prefijo que comparte con el
prompt anterior, que es lo único que guarda la caché.
"""
from dataclasses import dataclass

import numpy as np

from .trie import lcp

EMPTY = np.empty(0, dtype=np.uint32)


def recomputed(prev, tokens):
    """Tokens que hay que recalcular si `prev` está en caché."""
    return len(tokens) - lcp(prev, tokens)


def order_cost(order, prompts, cache=EMPTY):
    """Tokens recalculados en total al enviar `order` (ids) en secuencia."""
    total, prev = 0, cache
    for rid in order:
        total += recomputed(prev, prompts[rid])
        prev = prompts[rid]
    return total


@dataclass
class ServiceModel:
    """Tiempo de servicio de una petición, en segundos.

    Constantes provisionales; se reemplazan con las medidas en E3.
    """
    prefill_tps: float = 2000.0   # tokens de prompt por segundo
    overhead_s: float = 0.02      # costo fijo por petición
    decode_s: float = 0.0         # generación después del primer token

    def prefill_time(self, recomputed_tokens):
        return self.overhead_s + recomputed_tokens / self.prefill_tps


@dataclass
class PriceModel:
    """Costo en dólares de los tokens de entrada recalculados (parámetro)."""
    usd_per_million: float = 0.10

    def cost(self, tokens):
        return tokens / 1e6 * self.usd_per_million
