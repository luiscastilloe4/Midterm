"""Métricas de calidad (SQuAD) y de consistencia entre corridas."""
import re
import string
from collections import Counter


def normalize(text):
    """Normalización estándar del script oficial de SQuAD v1.1."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(pred, answers):
    return float(any(normalize(pred) == normalize(a) for a in answers))


def f1(pred, answers):
    def one(p, a):
        pt, at = normalize(p).split(), normalize(a).split()
        common = Counter(pt) & Counter(at)
        same = sum(common.values())
        if same == 0:
            return 0.0
        prec, rec = same / len(pt), same / len(at)
        return 2 * prec * rec / (prec + rec)
    return max(one(pred, a) for a in answers)


def agreement(runs):
    """Fracción de preguntas con la misma respuesta (normalizada) en todas las corridas.

    `runs` es una lista de listas: runs[corrida][pregunta] = texto.
    """
    n = len(runs[0])
    same = sum(len({normalize(run[i]) for run in runs}) == 1 for i in range(n))
    return same / n
