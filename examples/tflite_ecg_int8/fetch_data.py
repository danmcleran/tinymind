#!/usr/bin/env python3
# Copyright (c) 2027 Dan McLeran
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

They are the MIT-BIH Arrhythmia Database v1.0.0 on PhysioNet
(https://doi.org/10.13026/C2F305), which is made available under the Open Data
Commons Attribution License v1.0: one 77 MB zip file. The signals, headers
and beat labels of its 48 recordings are unpacked, each checked against
PhysioNet's SHA-256 checksums, and made read-only. Nothing is downloaded if
they are already there.
"""

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
import zipfile

SUMS = "https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt"
ZIP = "https://physionet.org/content/mitdb/get-zip/1.0.0/"
RECORDINGS = 48
KINDS = (".atr", ".dat", ".hea")


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120)


def matches(path, digest):
    if not os.path.exists(path):
        return False
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest() == digest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", help="where to put the recordings; keep it outside the repository")
    root = parser.parse_args().directory
    with get(SUMS) as response:
        sums = dict(reversed(line.split(maxsplit=1)) for line in response.read().decode().splitlines())
    # The recordings are named 100 to 234, in the database's top directory.
    wanted = {name: digest for name, digest in sums.items() if name[:3].isdigit() and name[3:] in KINDS}
    if len(wanted) != RECORDINGS * len(KINDS):
        raise RuntimeError(f"expected {RECORDINGS * len(KINDS)} files, PhysioNet lists {len(wanted)}")
    if all(matches(os.path.join(root, name), digest) for name, digest in wanted.items()):
        print(f"all {len(wanted)} files are already in {root}")
        return 0
    os.makedirs(root, exist_ok=True)
    with tempfile.TemporaryFile(dir=root) as archive:
        size = 0
        with get(ZIP) as response:
            while block := response.read(1 << 20):
                archive.write(block)
                size += len(block)
        print(f"downloaded {size / 1e6:.1f} MB", flush=True)
        with zipfile.ZipFile(archive) as z:
            # Only files directly in the archive's one directory: x_mitdb/
            # holds others with similar names.
            members = {i.filename.split("/")[1]: i for i in z.infolist() if i.filename.count("/") == 1}
            for name, digest in wanted.items():
                data = z.read(members[name])
                if hashlib.sha256(data).hexdigest() != digest:
                    raise RuntimeError(f"{name} does not have the published checksum")
                path = os.path.join(root, name)
                with open(path + ".part", "wb") as f:
                    f.write(data)
                os.chmod(path + ".part", 0o444)
                os.replace(path + ".part", path)
    print(f"{len(wanted)} files match their checksums in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
