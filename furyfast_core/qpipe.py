"""Parallel quantization pipeline: load as much as memory allows, quantize on N threads, save, release, load the next.

Each item (a layer, a shard) goes load -> process -> save on one worker thread. A weighted semaphore admits an item only while
the bytes of items in flight stay under `mem_budget`, so downloads of later items overlap the quantization of earlier ones and a
finished item's memory is freed before more is admitted. Nothing here knows about models: callers give three functions.
Network and torch both release the GIL, so threads (not processes) are enough."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


class _Budget:
    """Weighted semaphore. An item larger than the whole budget is admitted alone, so one oversized item cannot deadlock."""
    def __init__(self, total):
        self.total, self.used, self.peak, self.cv = total, 0, 0, threading.Condition()

    def acquire(self, n):
        with self.cv:
            while self.used and self.used + n > self.total:
                self.cv.wait()
            self.used += n
            self.peak = max(self.peak, self.used)

    def release(self, n):
        with self.cv:
            self.used -= n
            self.cv.notify_all()


def run(items, load, process, save, *, workers=10, mem_budget=40 * 2**30, size=lambda item: 0, on_done=None):
    """items: ordered list. load(item)->data, process(item,data)->result, save(item,result)->info; size(item)-> bytes held while in flight.
    Returns dict(results={item: info}, seconds, peak_bytes, workers). The first failure is raised after in-flight items finish."""
    budget, results, t0 = _Budget(mem_budget), {}, time.time()
    gate = threading.Semaphore(workers)   # at most `workers` items in flight; submission order is the item order

    def one(item):
        n = size(item)
        try:
            data = load(item)
            out = process(item, data)
            del data
            info = save(item, out)
            del out
            return info
        finally:
            budget.release(n)
            gate.release()

    errors, futures = [], {}
    with ThreadPoolExecutor(workers) as ex:
        for item in items:
            if errors:
                break
            gate.acquire()
            budget.acquire(size(item))
            futures[ex.submit(one, item)] = item
            for f in [f for f in futures if f.done()]:      # surface failures early, stop admitting new work
                item_f = futures.pop(f)
                try:
                    results[item_f] = f.result()
                    on_done and on_done(item_f, results[item_f], time.time() - t0)
                except BaseException as e:
                    errors.append(e)
        for f in as_completed(list(futures)):
            item_f = futures.pop(f)
            try:
                results[item_f] = f.result()
                on_done and on_done(item_f, results[item_f], time.time() - t0)
            except BaseException as e:
                errors.append(e)
    if errors:
        raise errors[0]
    return dict(results=results, seconds=time.time() - t0, peak_bytes=budget.peak, workers=workers)
