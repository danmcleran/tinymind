#!/usr/bin/env python3
# Copyright (c) 2026 Dan McLeran
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Download the recordings this example trains on.

They are part of the EEG Motor Movement/Imagery Dataset v1.0.0 on PhysioNet
(https://doi.org/10.13026/C28G6P), which is made available under the Open Data
Commons Attribution License v1.0. Of each subject's 14 runs, the example uses
the eyes-open baseline (run 1) and the six motor imagery runs: 763 files,
about 1.7 GB. Files that are already there and match PhysioNet's SHA-256
checksums are kept, so the script can be run again after an interruption.
"""

import argparse
import concurrent.futures
import hashlib
import os
import sys
import time
import urllib.request

BASE = "https://physionet.org/files/eegmmidb/1.0.0/"
SUBJECTS = 109
RUNS = (1, 4, 6, 8, 10, 12, 14)
CONNECTIONS = 4


def get(name):
    request = urllib.request.Request(BASE + name, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch(root, name, digest):
    """Returns the bytes downloaded, 0 if the file was already there."""
    path = os.path.join(root, name)
    if os.path.exists(path) and sha256(path) == digest:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(5):
        try:
            data = get(name)
        except OSError:
            data = b""
        if hashlib.sha256(data).hexdigest() == digest:
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return len(data)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{name}: no copy with the published checksum after 5 attempts")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", help="where to put the recordings; keep it outside the repository")
    root = parser.parse_args().directory
    sums = dict(reversed(line.split(maxsplit=1)) for line in get("SHA256SUMS.txt").decode().splitlines())
    names = [f"S{s:03d}/S{s:03d}R{r:02d}.edf" for s in range(1, SUBJECTS + 1) for r in RUNS]
    downloaded = 0
    with concurrent.futures.ThreadPoolExecutor(CONNECTIONS) as pool:
        jobs = [pool.submit(fetch, root, name, sums[name]) for name in names]
        for i, job in enumerate(jobs, 1):
            downloaded += job.result()
            if i % 50 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)} files, {downloaded / 1e6:.0f} MB downloaded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
