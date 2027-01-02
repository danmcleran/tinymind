"""Copyright (c) 2027 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Runs an importer's random models over several processes and sums up the
results: shared by random_models.py here and in ../import_tflite.
"""

import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile
import threading


def worker(seeds, keep, run_seed):
    """Runs run_seed(seed, directory), which returns (verdict, detail), for
    each seed. A verdict in capitals is a failure."""
    for seed in seeds:
        print(f"START {seed}", flush=True)
        with tempfile.TemporaryDirectory() as d:
            directory = d
            if keep:
                directory = os.path.join(keep, str(seed))
                os.makedirs(directory, exist_ok=True)
            try:
                verdict, detail = run_seed(seed, directory)
            except Exception as e:
                verdict, detail = "CRASHED", f"{type(e).__name__}: {e}"
        print(f"RESULT {seed}|{verdict}|" + " ".join(detail.split())[:600], flush=True)


def main(script, load):
    """Splits the seeds over processes and sums up their RESULT lines.
    load: returns a process's run_seed, after the slow imports."""
    p = argparse.ArgumentParser(description="Random models through an importer.")
    p.add_argument("--seed", type=int, default=1, help="the first seed")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--keep", help="a directory for the generated files")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(range(*(int(v) for v in a.worker.split(":"))), a.keep, load())
        return 0
    last = a.seed + a.count
    results = []

    def run(first):
        """The seeds first, first + jobs, ...: one process, and another for
        the rest if a seed ends it."""
        while first < last:
            job = subprocess.Popen([sys.executable, "-I", os.path.abspath(script), "--worker",
                                    f"{first}:{last}:{a.jobs}"] + (["--keep", a.keep] if a.keep else []),
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            started = None
            for line in job.stdout:
                if line.startswith("START "):
                    started = int(line.split()[1])
                elif line.startswith("RESULT "):
                    results.append(line[len("RESULT "):].rstrip("\n").split("|", 2))
                    started = None
            code = job.wait()
            if code == 0:
                return
            if started is None:
                results.append([first, "CRASHED", f"the process ended with {code} between two models"])
                return
            results.append([started, "CRASHED", f"the process ended with {code}"])
            first = started + a.jobs

    threads = [threading.Thread(target=run, args=(a.seed + k,)) for k in range(a.jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seen, refusals, bad = collections.Counter(), collections.Counter(), []
    for seed, verdict, detail in results:
        seen[verdict] += 1
        if verdict == "refused":
            # The reason without the operator's index, names and sizes.
            refusals[re.sub(r"'[^']*'|\d+", "#", detail.split(": ", 1)[-1])[:110]] += 1
        elif verdict.isupper():
            bad.append(f"seed {seed} {verdict}: {detail}")
    for verdict, n in seen.most_common():
        print(f"{n:6d} {verdict}")
    print("Most frequent refusals:")
    for reason, n in refusals.most_common(8):
        print(f"{n:6d} {reason}")
    print("\n".join(bad))
    done = sum(seen.values())
    if done != a.count:
        print(f"only {done} of {a.count} models gave a result")
    compared = sum(n for v, n in seen.items() if v.startswith("equal"))
    if compared * 10 < a.count:
        print(f"only {compared} of {a.count} models were compared: too few to mean anything")
    return 1 if bad or done != a.count or compared * 10 < a.count else 0
