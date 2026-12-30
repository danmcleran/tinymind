# Contributing to tinymind

Bug reports, questions, fixes and new features are welcome.

- **Questions and ideas:** open a [discussion](https://github.com/danmcleran/tinymind/discussions).
- **Bugs:** open an [issue](https://github.com/danmcleran/tinymind/issues) with the compiler and its flags, the `TINYMIND_ENABLE_*` macros you set, the commit or release, and a small program that shows the problem.
- **Security problems:** report them privately, as [SECURITY.md](SECURITY.md) describes.
- **Large changes:** open an issue first, so that we can agree on the design before you write the code. A small fix needs no issue.

tinymind is maintained by one person, so answers are best effort.

## Set up

You need a C++14 compiler, `make` and Boost.Test. On Debian or Ubuntu:

```bash
sudo apt install g++ make libboost-dev libboost-test-dev
export BOOST_HOME=/usr
make check                                               # every test suite and example
cd unit_test/nn && make clean && make && make run        # one suite
```

Python tools (importers, plots) belong in a virtual environment, not in the system Python.

## Rules for code

- **C++14.** Everything in `cpp/`, the tests and the examples has to build as C++14. Most builds use the compiler's default standard and do not notice newer features; `make check-cxx14` does.
- **No dynamic allocation** in the library. Headers under `cpp/` also have to compile without the standard library, floating point or an operating system, unless a feature macro turns those on. See [cpp/AGENTS.md](cpp/AGENTS.md).
- **Limits are enforced, not only written down.** If a function works only for some values, use a `static_assert`, or let the function saturate, clamp or return `false`. A comment is not enough.
- **Tests.** A fix comes with a test that fails without it. A limit is tested at its last allowed value and one past it.
- **Style.** Opening braces go on their own line, and so does `else`. Keep the line endings that a file has: some use CRLF.
- **The project's name** is written `tinymind`, in lowercase.

Changes to training arithmetic (rounding, optimizers, update rules) have more rules, because a small rounding change can stop a network from learning. Read "Fixed-point training arithmetic" in [AGENTS.md](AGENTS.md) first.

`AGENTS.md` and the files of the same name in the subdirectories are written for coding agents, but they are also the most complete description of the project's rules.

## Before you open a pull request

| Your change touches | Run |
|---|---|
| Anything but documentation | `make check` |
| `cpp/` | also `make check-cxx14`, `make header-selfcheck` and, if you have clang, `make check-clang` |
| A header added to or removed from `cpp/` | also `python3 -I tools/gen_src_forwarders.py`, and commit `src/` |
| `apps/` | also `make check-host-tools` |

If you cannot run one of these, open the pull request anyway and say so. CI runs these checks and more; the README lists [all of them](README.md#quality-gates).

## Pull requests

1. Fork the repository, make a branch, and open the pull request against `master`.
2. Keep it to one topic, and explain what was wrong or missing and how you tested the change.
3. CI starts once the maintainer approves the run. This applies to every pull request from outside the project.
4. All required checks have to pass, and the branch has to be up to date with `master`.
5. Pull requests are squash-merged, so the title becomes the commit's subject. Titles look like `fix(qmel): refuse FFTs with more bins than the band tables hold`.

Code written with an AI assistant is fine. You are responsible for it: read it, test it and be ready to explain it.

## License

tinymind is released under the [MIT License](LICENSE.txt), and contributions are accepted under the same license. Contribute only code that you have the right to license this way.
