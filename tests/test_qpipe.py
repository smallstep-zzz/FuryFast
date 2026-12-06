import threading
import time

import pytest

from furyfast_core import qpipe


def test_all_items_saved_and_memory_budget_respected():
    live, peak, lock, saved = [0], [0], threading.Lock(), {}

    def load(i):
        with lock:
            live[0] += 10
            peak[0] = max(peak[0], live[0])
        time.sleep(0.01)
        return i

    def save(i, r):
        with lock:
            live[0] -= 10
        saved[i] = r * 2
        return r

    res = qpipe.run(list(range(30)), load, lambda i, d: d, save, workers=8, mem_budget=35, size=lambda i: 10)
    assert sorted(saved) == list(range(30)) and saved[7] == 14
    assert peak[0] <= 30 and res["peak_bytes"] <= 30     # budget 35 admits 3 items of 10 at a time


def test_oversized_item_runs_alone_and_does_not_deadlock():
    out = qpipe.run([1, 2, 3], lambda i: i, lambda i, d: d, lambda i, r: r, workers=3, mem_budget=5, size=lambda i: 100)
    assert set(out["results"]) == {1, 2, 3}


def test_parallel_is_faster_than_serial_and_failure_propagates():
    t = time.time()
    qpipe.run(list(range(10)), lambda i: time.sleep(0.05), lambda i, d: None, lambda i, r: None, workers=10)
    assert time.time() - t < 0.3
    def boom(i, d):
        if i == 3:
            raise ValueError("bad shard")
    with pytest.raises(ValueError, match="bad shard"):
        qpipe.run(list(range(10)), lambda i: i, boom, lambda i, r: None, workers=4)
