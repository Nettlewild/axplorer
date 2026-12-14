import copy
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from logging import getLogger

import numpy as np
import torch

from src.datasets import detokenize
from src.envs.environment import do_score, do_stats
from src.utils import MAX_WORKERS


logger = getLogger()


class _CpuSink:
    def __init__(self, fn, decouple=False):
        self._fn = fn
        self._decouple = decouple
        self._queue = None
        self._thread = None
        self._error = None

    def start(self):
        if not self._decouple:
            return
        self._queue = queue.Queue()

        def consumer():
            try:
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    self._fn(*item)
            except Exception as e:
                self._error = e

        self._thread = threading.Thread(target=consumer, daemon=True)
        self._thread.start()

    def submit(self, *args):
        if self._decouple:
            if self._error is not None:
                raise self._error
            self._queue.put(args)
        else:
            self._fn(*args)

    def join(self):
        if self._decouple:
            self._queue.put(None)
            self._thread.join()
            if self._error is not None:
                raise self._error


@contextmanager
def cpu_sink(fn, decouple=False):
    sink = _CpuSink(fn, decouple)
    sink.start()
    try:
        yield sink
    finally:
        sink.join()


def sample_and_score_NN(model, args, stoi, itos, env, temp, temp_span=0):
    sample_batch_size = args.gen_batch_size
    todo = args.num_samples_from_model // sample_batch_size
    DETOK_CHUNK_SIZE = 1

    results = []
    total_invalid = 0
    total_malformed = 0
    avg_insertions = 0
    avg_deletions = 0
    score_time = 0.0
    all_processed_data = []
    results_lock = threading.Lock()

    executor = ProcessPoolExecutor(max_workers=min(MAX_WORKERS, args.num_workers))

    def process_batches(batches):
        nonlocal total_malformed, total_invalid, avg_insertions, avg_deletions, score_time
        all_data = [batch_numpy[j] for batch_numpy in batches for j in range(batch_numpy.shape[0])]
        detok_results = detokenize(all_data, args, env, executor=executor)
        n_malformed = len(all_data) - len(detok_results)
        # LOCAL SEARCH IN HERE
        score_start = time.time()
        valid_data, n_invalid, insertions, deletions, processed_data = do_score(detok_results, args=args, executor=executor)
        score_end = time.time()
        with results_lock:
            results.extend(valid_data)
            # think this is not needed: the number of invalid elements should be exactly n_invalid
            total_invalid += n_invalid
            total_malformed += n_malformed
            avg_insertions += sum(insertions)
            avg_deletions += sum(deletions)
            score_time += score_end - score_start
            all_processed_data.extend(processed_data)

    with cpu_sink(process_batches, decouple=True) as sink:
        pending_batches = []

        for i in range(todo):
            if temp_span > 0:
                curr_temp = temp + 0.1 * np.random.randint(temp_span + 1)
            else:
                curr_temp = temp
            if i % 100 == 0:
                with results_lock:
                    scored_so_far = len(results)
                logger.info(f"{i*sample_batch_size} / {todo * sample_batch_size} samples generated, {scored_so_far} scored")

            X_init = torch.empty((sample_batch_size, 1), dtype=torch.long)
            X_init[:, 0] = stoi["BOS"]
            X_init = X_init.to(args.device)
            top_k = args.top_k if args.top_k != -1 else None
            batch_numpy = model.generate(X_init, args.max_len + 1, temperature=curr_temp, top_k=top_k, do_sample=True).cpu().numpy()

            pending_batches.append(batch_numpy)

            if len(pending_batches) >= DETOK_CHUNK_SIZE:
                sink.submit(pending_batches)
                pending_batches = []

        if pending_batches:
            sink.submit(pending_batches)

    executor.shutdown(wait=True)

    do_stats(total_invalid, all_processed_data)

    search_stats = make_search_stats(
        args, len(all_processed_data), len(results), total_invalid, total_malformed, avg_insertions, avg_deletions, score_time
    )
    return results, search_stats


def make_search_stats(args, n_processed, n_valid, n_invalid, n_malformed, sum_insertions, sum_deletions, score_time):
    # same rule as _do_score: always_search -> every sample, redeem_only -> only the invalid ones
    if args.always_search:
        num_local_searches = n_processed
    elif args.redeem_only:
        num_local_searches = n_invalid
    else:
        num_local_searches = 0
    return {
        "num_malformed": n_malformed,
        "num_local_searches": num_local_searches,
        "num_valid": n_valid,
        "num_invalid": n_invalid,
        "avg_insertions": sum_insertions / num_local_searches if num_local_searches > 0 else 0,
        "avg_deletions": sum_deletions / num_local_searches if num_local_searches > 0 else 0,
        "searches_per_second": num_local_searches / score_time if score_time > 0 else 0.0,
    }


def sample_and_score_rnd_flip(population, args, env):
    """
    Random flip branch of train.py (--flip_ratio 1), used instead of the transformer.
    Flips a copy of every graph of the population (DataPoint.random_flip), then scores it with do_score,
    so local search is applied exactly as for the samples of the model (always_search / redeem_only).
    Returns the valid graphs: they are the population of the next epoch.
    """
    if not population:
        raise ValueError("random flip: empty population, nothing to flip")
    # one generator per call, seeded from the global numpy stream (saved in the checkpoint): reproducible flips
    rng = np.random.default_rng(np.random.randint(2**31 - 1))
    flipped = []
    for d in population:
        c = copy.deepcopy(d)  # never modify the graphs of the current population in place
        c.random_flip(args.edges_ratio, args.flip_prob, rng)
        flipped.append(c)
    n_flips = sum(c.last_flips for c in flipped)
    logger.info(f"Random flip: {len(flipped)} graphs, {n_flips / len(flipped):.2f} flipped pairs per graph on average")

    score_start = time.time()
    valid_data, n_invalid, insertions, deletions, processed_data = do_score(flipped, args=args)
    score_time = time.time() - score_start

    do_stats(n_invalid, processed_data)
    search_stats = make_search_stats(
        args, len(processed_data), len(valid_data), n_invalid, 0, sum(insertions), sum(deletions), score_time
    )
    return valid_data, search_stats
