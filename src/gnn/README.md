# Stockfish with a graph net instead of NNUE

This branch is Stockfish dev of 28 December 2026 (`2d917461`) with another static evaluation: a graph net in which every piece looks at
every other piece. The net gives one number, the value of the position. It gives no policy: move ordering and pruning are Stockfish's own.

| Net | Channels | Trained on | Use |
|---|---|---|---|
| `pairnet19` | 128 | 8 billion positions | the main net, default of the branch `pairnet19` |
| `pairnet19w` | 192 | 8 billion positions, 12% of them from searches | the backup: better per node, slower. Default of the branch `pairnet19w` |

## Building

In `src`, as usual for Stockfish:

```
make -j build ARCH=native COMP=clang                   # the default net of the branch
make -j build ARCH=native COMP=clang NET=pairnet19w    # the other net
make -j build ARCH=native COMP=clang NET=nnue          # Stockfish with its own net, nothing changed
```

- `profile-build` instead of `build` works too and is faster: 4 to 5% on a Ryzen 9955HX with `COMP=mingw`.
- The net is part of the program. `make` takes it from the branch `nets` of this repository, so that the branches with code stay small.
- Processors: AVX-512 with VNNI, AVX2 with BMI2 (`ARCH=x86-64-bmi2` or `x86-64-avxvnni`), or ARM with 64 bits (`armv8` or
  `armv8-dotprod`). All give the same scores and nodes: `bench 16 1 13` is 2386117 for `pairnet19` and 2551435 for `pairnet19w`.
- `ARCH=native` on an ARM server such as a Grace also uses the I8MM instructions. The ARM build is tested in an emulator only, so its speed
  is not known.
- Windows: in an MSYS2 UCRT64 shell (not Git Bash) `COMP=mingw` instead of `COMP=clang`, with the packages gcc, clang and git. `COMP=clang`
  needs `lld` there and is not tested.
- With `COMP=gcc` or `COMP=mingw` the code of the net is still compiled by Clang, which must be there (`NETCXX=` gives its name),
  because GCC makes that part slower. Without a `clang++` the compiler of the build does it, with the same scores.

## Training a net

The branch `pairnet` of https://github.com/gekkehenker/nnue-pytorch trains both nets (`docs/pairnet.md` there), and the branch `pairnet` of
https://github.com/gekkehenker/nettest has recipes that train a net and test it with this engine. Their `.nnue` files go into `EvalFile`.

## Net files

A net file holds the integers that the engine calculates with, most of them in 8 bits and some in 16: 3.0 MB for `pairnet19` and 4.5 MB for
`pairnet19w`. `gnn/compact.h` describes the format and reads it. The engine also reads files with 32-bit floats, seven times as large, which
older tools wrote. It rounds those when it loads them, so both give exactly the same scores.

The last part of a file says in which steps each input of the output net is rounded to 8 bits. The trainer chooses them as fine as the
largest values allow (`steps` in `gnn/kernels/head.h`). Files from before 2 January 2027 have no such part, and then all inputs get the same
coarse steps, as they had when those nets were made.

## Options

- `EvalFile`: another net of the same kind. The environment variable `NET_FILE` changes the default.
- `NetScale`: Stockfish's units per logit of the net, before `evaluate.cpp` scales by material. Stockfish's search margins expect scores
  of a certain size, this makes ours fit.

## What is where

- `gnn/network.h`, `gnn/network.cpp`: take the place of `nnue/network.h`, `nnue/nnue_accumulator.h` and `nnue/nnue_misc.h`, with the
  same classes and functions. So `search.cpp`, `evaluate.cpp` and the threads are those of Stockfish, unchanged.
- `gnn/kernels/`: the arithmetic of the net. `slots.h` is the fast code, its first lines say how it works. `looped.h` and `facts.h` are the
  older code from the repository `chess-transformer-eval`, which reads the net's file and is what `NET_CHECK` compares with. The interface
  is `net_api.h`. `neon.h` has the x86 instructions they use, for ARM processors. To take over a faster version, copy the files and check that `bench` still gives the same number of nodes.
- `gnn/compact.h`: reads the net files.
- Changes elsewhere, all of them only with a graph net: the names of the options and the loading in `engine.cpp`, no lists of threats
  for NNUE in `Position::do_move`, a few lines in `Makefile`, `scripts/gnn_net.sh`.

To take over a newer Stockfish: merge its `master` into this branch. Conflicts can only come up in the few lines above.

## Checks

- `CXXFLAGS=-DNET_CHECK make ...` compares 1 in 997 evaluations of a search with a slow and simple calculation, and prints how the
  states were made. It must say `0 bad`.
  It is for one search thread, and prints when the program ends.
- `gnn/kernels/check_neon.cpp` compares every function of `neon.h` with the real instruction of an x86 processor. Its first lines say how.

## Training positions from the search

`CXXFLAGS=-DNET_RECORD make ...` gives an engine that writes down some of the positions it evaluates, one in `NET_RECORD_RATE` (30), to the
file in the environment variable `NET_RECORD_OUT`. It works with any number of threads. The format is that of the `.bin` files in
`chess-transformer-eval`, where `scripts/search_positions.sh` uses it. The scores in the file are those of the net itself, so the positions
need other labels before a net can learn from them.

## License

- The code of the net, which is `gnn/kernels/`, `gnn/compact.h` and `gnn/record.h`, is under the GNU Affero General Public License,
  version 3: see `gnn/LICENSE`. Who lets others use a changed version over a network must offer them the source code too.
- Everything else stays under Stockfish's own license, the GNU General Public License, version 3 or later. That includes `gnn/network.h` and
  `gnn/network.cpp`, which contain parts of Stockfish.
- Section 13 of both licenses allows the two in one program. The rule about use over a network then holds for the whole program.
