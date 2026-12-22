#!/usr/bin/env bash
# Executed inside the same Arm64 PyTorch image as mining.
set -euo pipefail
out=$1
shard=$2
[[ "$shard" =~ ^[0-3]$ ]]
threads=${SLURM_CPUS_PER_TASK:-24}
mkdir "$out"
echo "sampler start $(date -u) threads=$threads"
c++ --version | head -1
c++ -O3 -std=c++17 -pthread generate.cpp -o "$out/generate"
"$out/generate" "$((62230017+shard))" 131072 "$threads" > "$out/train-$shard.csv"
python -Bu c6_pool.py node "$out" --shard "$shard"
echo "sampler done $(date -u)"
