"""Generación de prompts y llegadas.

Dos fuentes:
- sintética: instrucción + documento + pregunta con tokens aleatorios
  (para el simulador; el largo de cada pieza es configurable);
- SQuAD: el mismo esquema con texto real, tokenizado por el servidor.
"""
import json
from dataclasses import dataclass

import numpy as np


@dataclass
class Request:
    rid: int
    tokens: np.ndarray
    arrival: float = 0.0
    deadline: float = float("inf")
    instr: int = 0
    doc: int = 0


def synthetic_prompts(n, q_per_doc, n_instr=1, len_instr=300, len_doc=1000,
                      len_q=20, vocab=32000, seed=0):
    """n prompts = instrucción + documento + pregunta.

    Cada documento tiene `q_per_doc` preguntas y cada petición usa una de
    `n_instr` instrucciones al azar. Devuelve Requests en orden aleatorio,
    que es el "orden de llegada". rid = posición en ese orden.
    """
    rng = np.random.default_rng(seed)
    n_docs = max(1, n // q_per_doc)
    instrs = [rng.integers(1, vocab, len_instr, dtype=np.uint32) for _ in range(n_instr)]
    docs = [rng.integers(1, vocab, len_doc, dtype=np.uint32) for _ in range(n_docs)]
    reqs = []
    for i in range(n):
        d = i % n_docs
        k = int(rng.integers(n_instr))
        q = rng.integers(1, vocab, len_q, dtype=np.uint32)
        reqs.append(Request(rid=0, tokens=np.concatenate([instrs[k], docs[d], q]),
                            instr=k, doc=d))
    perm = rng.permutation(n)
    reqs = [reqs[j] for j in perm]
    for rid, r in enumerate(reqs):
        r.rid = rid
    return reqs


def add_poisson_arrivals(reqs, rate, wait_limit, seed=0):
    """Llegadas Poisson con tasa `rate` (peticiones/s) y plazo = llegada + W."""
    rng = np.random.default_rng(seed + 1)
    t = np.cumsum(rng.exponential(1.0 / rate, len(reqs)))
    for r, a in zip(reqs, t):
        r.arrival = float(a)
        r.deadline = float(a) + wait_limit
    return reqs


INSTRUCTIONS = [
    "Answer the question using only the passage. Reply with a short span copied from the passage.",
    "You are a reading comprehension assistant. Give the shortest exact answer found in the passage.",
    "Read the passage and extract the answer to the question. Output only the answer text.",
]


def load_squad(path, n_questions, seed=0):
    """Toma `n_questions` preguntas de SQuAD v1.1 dev agrupadas por párrafo."""
    with open(path) as f:
        data = json.load(f)["data"]
    paragraphs = [p for art in data for p in art["paragraphs"]]
    rng = np.random.default_rng(seed)
    items = []
    for j in rng.permutation(len(paragraphs)):
        p = paragraphs[j]
        for qa in p["qas"]:
            items.append({"context": p["context"], "question": qa["question"],
                          "answers": [a["text"] for a in qa["answers"]], "doc": int(j)})
            if len(items) == n_questions:
                return items
    return items


def squad_prompt_text(item, instr_id):
    return (f"{INSTRUCTIONS[instr_id]}\n\nPassage: {item['context']}\n\n"
            f"Question: {item['question']}\nAnswer:")


def add_session_arrivals(reqs, session_rate, question_gap, wait_limit, seed=0):
    """Llegadas por sesiones: cada documento abre una sesión y sus preguntas
    llegan seguidas.

    Las sesiones empiezan con tasa Poisson `session_rate` (sesiones/s) en
    orden aleatorio de documento; dentro de una sesión, las preguntas llegan
    con huecos exponenciales de media `question_gap` segundos.
    """
    rng = np.random.default_rng(seed + 2)
    by_doc = {}
    for r in reqs:
        by_doc.setdefault(r.doc, []).append(r)
    docs = list(by_doc)
    rng.shuffle(docs)
    start = 0.0
    for d in docs:
        start += rng.exponential(1.0 / session_rate)
        t = start
        for r in by_doc[d]:
            t += rng.exponential(question_gap)
            r.arrival = float(t)
            r.deadline = float(t) + wait_limit
    return reqs
