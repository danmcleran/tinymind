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
"""Compiles and runs every ```cpp block of the README and the docs front page.

A block with an `int main` is a program and is built as it stands. Any other
block is a fragment: its #include lines stay at the top and the rest becomes
the body of a function. Either way the block has to compile with -Werror, link,
and exit with 0, so a fragment declares everything it uses, and a program that
claims to learn something returns non-zero when it did not.

A block that cannot be built has the reason in a comment on the line above it:

    <!-- not compiled: needs Boost -->

Usage: check_readme_code.py [--cxx "g++ -std=c++14"] [--only TEXT] [--keep DIR]
"""
import argparse
import concurrent.futures
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILES = ("README.md", "docs/index.md")
FLAGS = ["-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
         "-Icpp", "-Icpp/include", "-Iinclude",
         "-DTINYMIND_ENABLE_FLOAT=1", "-DTINYMIND_ENABLE_STD=1",
         "-DTINYMIND_USE_TANH_8_8=1", "-DTINYMIND_USE_SIGMOID_8_8=1",
         "-DTINYMIND_USE_TANH_16_16=1", "-DTINYMIND_USE_SIGMOID_16_16=1"]
# A fragment shows how to declare and call something; what it then does with
# the result is the reader's business.
FRAGMENT_FLAGS = ["-Wno-unused-variable", "-Wno-unused-but-set-variable",
                  "-Wno-unused-local-typedefs", "-Wno-unused-local-typedef",
                  "-Wno-unknown-warning-option"]
SKIP = re.compile(r"<!--\s*not compiled:\s*(\S.*?)\s*-->")


def blocks(path):
    """(line number, heading, code lines, reason not to compile or None)"""
    lines = path.read_text(encoding="utf-8").split("\n")
    heading = ""
    i = 0
    while i < len(lines):
        if lines[i].startswith("#"):
            heading = lines[i].lstrip("# ")
        if lines[i].startswith("```cpp"):
            end = lines.index("```", i + 1)
            above = next((l for l in reversed(lines[:i]) if l.strip()), "")
            skip = SKIP.search(above)
            yield i + 1, heading, lines[i + 1:end], skip and skip.group(1)
            i = end
        elif lines[i].startswith("```"):
            i = lines.index("```", i + 1)
        i += 1


def source(code):
    if any(re.match(r"\s*int main\s*\(", line) for line in code):
        return "\n".join(code) + "\n", []
    includes = [line for line in code if line.startswith("#include")]
    body = [line for line in code if not line.startswith("#include")]
    return "\n".join(includes + ["static void fragment()", "{"] + body +
                     ["}", "int main()", "{", "    fragment();", "    return 0;", "}"]) + "\n", FRAGMENT_FLAGS


def check(job):
    name, code, cxx, tables, out = job
    text, extra = source(code)
    cpp = out / (name + ".cpp")
    cpp.write_text(text, encoding="utf-8")
    exe = out / name
    build = subprocess.run(cxx + FLAGS + extra + [str(cpp), str(tables), "-o", str(exe)],
                           cwd=ROOT, capture_output=True, text=True)
    if build.returncode:
        return "does not compile", build.stderr
    try:
        run = subprocess.run([str(exe)], cwd=out, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "did not finish in 120 s", ""
    if run.returncode:
        return "exited with %d" % run.returncode, run.stdout + run.stderr
    return None, run.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--only", help="only blocks under a heading that contains this text")
    parser.add_argument("--keep", help="write the extracted files here and leave them")
    args = parser.parse_args()
    cxx = shlex.split(args.cxx)

    with tempfile.TemporaryDirectory() as scratch:
        out = pathlib.Path(args.keep or scratch).resolve()
        out.mkdir(parents=True, exist_ok=True)
        tables = out / "lookupTables.o"
        subprocess.run(cxx + FLAGS + ["-c", "cpp/lookupTables.cpp", "-o", str(tables)], cwd=ROOT, check=True)

        jobs, labels, skipped = [], [], 0
        for file in FILES:
            for line, heading, code, skip in blocks(ROOT / file):
                label = "%s:%d (%s)" % (file, line, heading)
                if args.only and args.only.lower() not in heading.lower():
                    continue
                if skip:
                    print("skipped  %s: %s" % (label, skip))
                    skipped += 1
                    continue
                name = "%s_%d" % (re.sub(r"\W", "_", file), line)
                jobs.append((name, code, cxx, tables, out))
                labels.append(label)

        failed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
            for label, (problem, output) in zip(labels, pool.map(check, jobs)):
                if problem:
                    failed += 1
                    print("FAIL     %s: %s\n%s" % (label, problem, output))
                else:
                    print("ok       %s" % label)

    print("check_readme_code: %d blocks compile and run, %d do not, %d skipped" % (len(jobs) - failed, failed, skipped))
    # No blocks at all means the extraction broke, not that all is well.
    return 1 if failed or not jobs else 0


if __name__ == "__main__":
    sys.exit(main())
