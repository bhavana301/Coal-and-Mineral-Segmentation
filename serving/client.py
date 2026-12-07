"""Concurrent Triton requests with measured client-observed latency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import tritonclient.http as http


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="localhost:8000")
    p.add_argument("--requests", type=int, default=40)
    p.add_argument("--concurrency", type=int, default=4)
    a = p.parse_args()
    if min(a.requests, a.concurrency) < 1:
        p.error("Requests and concurrency must be positive")
    data = np.random.default_rng(42).standard_normal((1, 3, 360, 640), dtype=np.float32)

    def request(_):
        # HTTP clients are not shared between threads.
        with http.InferenceServerClient(a.url) as client:
            inp = http.InferInput("pixel_values", data.shape, "FP32")
            inp.set_data_from_numpy(data)
            start = time.perf_counter()
            result = client.infer("segformer", [inp], outputs=[http.InferRequestedOutput("logits")])
            elapsed = time.perf_counter() - start
            logits = result.as_numpy("logits")
            if logits.shape != (1, 2, 360, 640) or not np.isfinite(logits).all():
                raise RuntimeError("Unexpected server output")
            return elapsed

    request(0)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        durations = list(pool.map(request, range(a.requests)))
    wall = time.perf_counter() - start
    print(json.dumps({"requests": a.requests, "concurrency": a.concurrency,
                      "p50_ms": float(np.percentile(durations, 50)*1000),
                      "p95_ms": float(np.percentile(durations, 95)*1000),
                      "requests_per_second": a.requests/wall}, indent=2))


if __name__ == "__main__":
    main()
