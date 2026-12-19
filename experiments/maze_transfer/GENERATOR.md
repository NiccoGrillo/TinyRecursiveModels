# Independent 30 × 30 maze replication

[generate.cpp](generate.cpp) builds an evaluation set for measuring transfer to fresh mazes. It reads no dataset, weights or model predictions. The official training split supplied summary statistics and a check of the route convention. Only the development check below used seed 29111. Reserve a different, prospectively fixed seed for the replication. Keep these examples out of training and model selection.

The [HRM paper, §3.1](https://arxiv.org/html/2506.21734v3#S3.SS1) describes a difficulty filter on randomly generated mazes. [Searchformer’s generator](https://github.com/facebookresearch/searchformer/blob/main/searchformer/maze.py#L351-L365) draws a fixed wall count between 270 and 450 on a 30 × 30 board. The official Maze-Hard training split includes boards with fewer than 270 walls. We use conditionally independent walls and document this as a separate replication distribution. The [EBR paper, Appendix D](https://arxiv.org/html/2611.08977v1#A4) gives the directional tie convention.

## Reproduce the development check

Run from the TRM repository root. Place the executable, compiler temporary files and CSV outside the repository. The three arguments are the seed, requested row count and number of workers.

```bash
set -euo pipefail
umask 077
export TMPDIR="$PWD/../ph-energy"
/usr/bin/clang++ -std=c++17 -O3 -pthread experiments/maze_transfer/generate.cpp \
    -o ../ph-energy/maze-transfer-generator
../ph-energy/maze-transfer-generator 29111 256 4 > ../ph-energy/maze-transfer-dev.csv
shasum -a 256 ../ph-energy/maze-transfer-dev.csv
```

The expected SHA-256 is `e2a9744ad05956dabb59d504b1069ee7250b2e309ddc82748c264cea7adf5246`. The output is an LF-terminated CSV with header `source,question,answer,rating`. Source is empty. Question and answer preserve all 900 row-major characters including spaces. Walls are `#`, endpoints are `S` and `G`, and the answer marks interior route cells with `o`. Runtime and the last accepted attempt count go to standard error.

## Sampling and labels

1. Index attempts from zero. Each attempt starts its own SplitMix64 sequence at `mix(mix(seed) + attempt)` using unsigned 64-bit arithmetic. Bounded integers use rejection sampling to remove modulo bias. Workers process contiguous blocks of 8,192 attempts. The writer merges them by attempt index. A fixed seed yields the same prefix at any worker count and requested length.
2. Draw an integer uniformly from 19,661 through 32,768 inclusive. Dividing by 65,536 gives the wall probability on a 16-bit grid between 0.3 and 0.5. Draw walls independently given this probability. The implementation uses one random bit per cell per probability bit. Processing low bits first, AND with a random mask halves the current wall probability, while OR replaces it by half of one plus the current probability.
3. Draw an ordered pair of distinct open cells uniformly without replacement, equivalent to taking the first two cells of a uniform shuffle. Try exactly this pair. A rejected pair discards the entire layout.
4. Require a shortest route with **at least 110 vertices**, counting both endpoints. A bitset flood first rejects cases reaching the goal in at most 108 edges or exhausting the reachable component. A FIFO breadth-first search then checks connectivity and records the first predecessor in down, left, right, up order. The result is the earliest shortest route in that order. The rating equals the count of `o` plus two.
5. Keep the first accepted board per wall mask up to rotations and reflections. Ignore endpoints for this check. Output the original sampled orientation. The generator deduplicates within one invocation. Before evaluation, check for overlap across separately generated files and the reference splits. [validate.py](validate.py) performs the separate reference check using the official test wall masks.

## Data-only checks

On Apple arm64 with Apple Clang 21, the 256th row arrived at attempt 13,723,312. Four workers took 1.41 seconds and one took 4.17 seconds. Their outputs were byte-identical. An `-O2` build with three workers reproduced the first 128 rows of the `-O3` run. Linear extrapolation gives about **23 seconds for 4,096 rows** on the same host, before validation. This is an estimate based on the development run.

A separate scalar search checked the bitset filter on the first 500,000 attempts. All seven eligible mazes survived and every connected maze below the threshold was rejected. An independent backward search from the goal followed by greedy directional tie-breaking reproduced every development answer and all 1,000 training answers. Across those 1,256 rows, all wall layouts were distinct under rotation and reflection.

| Sample | Rows | Mean walls ± sample SD | Mean route vertices ± sample SD | Vertex range |
|---|---:|---:|---:|---:|
| Official training file | 1,000 | 333.67 ± 23.98 | 115.06 ± 5.43 | 110–147 |
| Development, seed 29111 | 256 | 336.03 ± 23.28 | 114.74 ± 5.09 | 110–137 |

These summaries check scale. They cannot establish equality of the two distributions.
