"""Independent RGL scenes, synchronized at every PPO update."""
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_EXCEPTION
from concurrent.futures.process import BrokenProcessPool
from threading import BrokenBarrierError

import numpy as np

from rl.p2 import BATCH, Trainer, condition
from rk_sim.runner import make_engine, ShotSequencer


def cpu_slots():
    slots = len(os.sched_getaffinity(0))
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            slots = min(slots, int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, slots)


def capacity():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    try:
        free = int(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', device],
            text=True, timeout=3).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1
    # Each independent CUDA/OptiX context uses about 1.2 GiB on the target PC.
    return max(1, min(cpu_slots(), (free-600)//1350))


def batch_size(workers):
    return max(BATCH, 4 * workers)


def candidates(limit):
    # Always measure the actual ceiling, even on a non-power-of-two machine.
    n = 1
    while n < limit:
        yield n
        n += 1 << max(0, n.bit_length() - 2)
    yield limit


def resource_failure(exc):
    # Some native CUDA failures kill the process without a Python exception.
    if isinstance(exc, (MemoryError, BrokenProcessPool)):
        return True
    msg = str(exc).lower().replace('_', ' ')
    return isinstance(exc, RuntimeError) and any(s in msg for s in (
        'out of memory', 'outofmemory', 'memory allocation', 'memoryallocation',
        'failed to allocate', 'bad alloc', 'cannot allocate memory'))


def _init(event, barrier):
    global stop, ready
    stop, ready = event, barrier
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())


def _collect(root, seed, n, version, probe=False):
    import torch
    actor = Trainer(root, collect_only=True)
    if actor.total != version:
        raise RuntimeError('Rollout checkpoint differs from the active policy')
    actor.seed = seed
    torch.manual_seed(seed)
    c = condition(seed)
    engine = make_engine(c, seed=seed)
    try:
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None, prediction_only=True)
        seq.start_series(n)
        started = None
        while actor.count < n and not stop.is_set():
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            actor.frame(seq, key, frame)
            seq.tick()
            if probe and started is None:
                # Exclude process startup and the first CUDA frame. Measure the
                # same shot in all scenes, including real LiDAR and inference.
                try:
                    ready.wait(timeout=90)
                except BrokenBarrierError:
                    if stop.is_set():
                        return None
                    raise
                started = time.perf_counter()
        if probe:
            return (started, time.perf_counter()) if actor.count == n else None
        # Copy by value. A sweep contains many small tensors, which would
        # otherwise each occupy an IPC descriptor in the learner.
        return pickle.dumps(actor.rollouts, protocol=5)
    finally:
        engine.destroy()
        actor.close()


def _evaluate(root, seed, n):
    from tools.eval_early import evaluate_live
    evaluator = Trainer(root, evaluate=True, write_log=False)
    evaluator.validation_progress = True
    try:
        return evaluate_live(evaluator, seed, n, stop.is_set)
    finally:
        evaluator.close()


class Collectors:
    def __init__(self, workers):
        ctx = mp.get_context('spawn')
        self.stop = ctx.Event()
        self.ready = ctx.Barrier(workers)
        self.workers = workers
        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                                        initargs=(self.stop, self.ready))

    def _wait(self, jobs, due):
        while True:
            done, pending = wait(jobs, timeout=.2, return_when=FIRST_EXCEPTION)
            for job in done:
                if job.exception() is not None:
                    job.result()
            if not pending:
                return [job.result() for job in jobs]
            if due():
                self.stop.set()
                self.ready.abort()

    def benchmark(self, trainer, due):
        jobs = [self.pool.submit(_collect, trainer.root, 73331, 1, trainer.total, True)
                for _ in range(self.workers)]
        spans = self._wait(jobs, due)
        if None in spans or due():
            return None
        return self.workers / (max(end for _, end in spans) - min(start for start, _ in spans))

    def collect(self, trainer, n, due):
        jobs = []
        for i in range(min(n, self.workers)):
            seed = trainer.seed + trainer.count + i
            size = n // self.workers + int(i < n % self.workers)
            jobs.append(self.pool.submit(_collect, trainer.root, seed, size, trainer.total))
        # Complete the entire gather before committing any shot. A failed
        # group can then be retried without duplicate records or updates.
        batches = self._wait(jobs, due)
        for batch in batches:
            for row, episode in pickle.loads(batch):
                trainer.count += 1
                trainer.accept(row, episode, auto_save=False)
        trainer.save()

    def evaluate(self, root, seed, n, due):
        return self._wait([self.pool.submit(_evaluate, root, seed, n)], due)[0]

    def close(self):
        self.stop.set()
        self.ready.abort()
        self.pool.shutdown(wait=True, cancel_futures=True)
