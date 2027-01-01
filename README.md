# Nets for the engines on the branches pairnet19 and pairnet19w

`make` takes the default net of a branch from here. The number in a name is the start of the SHA-256 of the file.

| File | Size | Net |
|---|---|---|
| `pairnet19-f3f4a810612f.net` | 3.0 MB | pairnet19, trained on 8 billion positions |
| `pairnet19w-cfc1ee6f7f6e.net` | 4.5 MB | pairnet19w, trained on 8 billion positions, 12% of them from searches |

These hold the integers that the engine calculates with, most of them in 8 bits and some in 16.

The two large files, `pairnet19-8e0df90ec362.net` and `pairnet19w-94e49c9e174b.net`, are the same two nets with 32-bit floats. Only commits
from before 2 January 2027 use them. The engine rounds them to exactly the same integers.
