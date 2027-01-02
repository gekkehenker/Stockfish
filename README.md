# Nets for the engines on the branches pairnet19 and pairnet19w

`make` takes the default net of a branch from here. The number in a name is the start of the SHA-256 of the file.

| File | Size | Net |
|---|---|---|
| `pairnet19-ea03f30780b7.net` | 3.0 MB | pairnet19, trained on 8 billion positions |
| `pairnet19w-75a13c84da9f.net` | 4.5 MB | pairnet19w, trained on 8 billion positions, 12% of them from searches |

These hold the integers that the engine calculates with, most of them in 8 bits and some in 16.

The other files are the same two nets, for older commits:
- `pairnet19-f3f4a810612f.net`, `pairnet19w-cfc1ee6f7f6e.net`: with one coarse step size for all inputs of the output net instead of the
  finest that fits for each, so a little less exact.
- `pairnet19-8e0df90ec362.net`, `pairnet19w-94e49c9e174b.net`: with 32-bit floats, seven times as large. The engine rounds them to the same
  integers as the two above.
