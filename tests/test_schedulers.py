import numpy as np

from src.cost import EMPTY, ServiceModel
from src.schedulers import DFSEDF, FCFS, KLPM, LPM
from src.simulator import simulate
from src.workload import Request, add_poisson_arrivals, synthetic_prompts

A = lambda *x: np.array(x, dtype=np.uint32)


def stream(rate=3.0, w=5.0, n=300, seed=0):
    reqs = synthetic_prompts(n, 10, n_instr=3, len_instr=30, len_doc=100, len_q=4, seed=seed)
    return add_poisson_arrivals(reqs, rate, w, seed)


def test_simulation_is_deterministic():
    a = simulate(stream(), DFSEDF(0.2, 0.5))
    b = simulate(stream(), DFSEDF(0.2, 0.5))
    assert a.order == b.order and np.array_equal(a.ttft, b.ttft)


def test_klpm_limits():
    s = stream()
    assert simulate(s, KLPM(1)).order == simulate(s, FCFS()).order
    assert simulate(s, KLPM(10**9)).order == simulate(s, LPM()).order


def test_edf_sends_the_urgent_request_first():
    svc = ServiceModel(prefill_tps=10.0, overhead_s=0.0)
    p = DFSEDF(delta=0.0, h=1.0, service=svc)
    p.reset()
    late = Request(0, A(9, 9), arrival=0.0, deadline=1.5)    # holgura 1.5-0-0.2 = 1.3
    soon = Request(1, A(1, 1), arrival=0.0, deadline=0.9)    # holgura 0.7 -> urgente
    calm = Request(2, A(1, 2), arrival=0.0, deadline=50.0)
    pending = {0: late, 1: soon, 2: calm}
    assert p.pick(pending, EMPTY, 0.0) == 1
