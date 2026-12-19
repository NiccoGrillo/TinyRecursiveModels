// Deterministic data generator for the 30x30 Maze-Hard replication.
// Usage: generate SEED ROWS WORKERS > mazes.csv
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using std::uint32_t;
using std::uint64_t;
constexpr int N = 30, S = N + 2, min_vertices = 110;
constexpr uint32_t interior = 0x7ffffffeU;
using Grid = std::array<uint32_t, S>;  // row masks, including a one-cell closed border

// SplitMix64. Use unsigned arithmetic and an explicit uniform sampler so neither
// the standard-library distribution implementation nor scheduling changes a row.
uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Random {
    uint64_t state;
    uint64_t next() { return mix(state += 0x9e3779b97f4a7c15ULL); }
    uint64_t below(uint64_t bound) {
        uint64_t x;
        do x = next(); while (x < (-bound) % bound);
        return x % bound;
    }
};

Grid draw_grid(Random& rng) {
    // Sample one p on the 16-bit grid in [0.3, 0.5]. Each step updates
    // P(wall) to (P(wall) + bit)/2 using 64 independent coin flips at once.
    const uint32_t threshold = 19661 + rng.below(32768 - 19661 + 1);
    std::array<uint64_t, N/2> walls{};
    for (int bit = 0; bit < 16; ++bit) {
        if ((threshold >> bit) & 1) {
            for (auto& w : walls) w |= rng.next();
        } else {
            for (auto& w : walls) w &= rng.next();
        }
    }
    Grid open{};
    for (int i = 0; i < N/2; ++i) {
        open[2*i+1] = interior & ~walls[i];
        open[2*i+2] = interior & ~(walls[i] >> 32);
    }
    return open;
}

bool contains(const Grid& grid, int cell) {
    return (grid[cell / S] >> (cell % S)) & 1;
}

// Equivalent to taking the next element from a uniformly shuffled open-cell
// list. Fall back to an explicit list for exceptionally sparse grids.
int endpoint(const Grid& open, int exclude, Random& rng) {
    for (int i = 0; i < 24; ++i) {
        const int j = rng.below(N*N);
        const int v = (1 + j/N)*S + 1 + j%N;
        if (v != exclude && contains(open, v)) return v;
    }
    std::array<int, N*N> cells;
    int count = 0;
    for (int v = 0; v < S*S; ++v)
        if (v != exclude && contains(open, v)) cells[count++] = v;
    return count ? cells[rng.below(count)] : 0;
}

// Reject every maze reaching G within 108 edges, or whose accessible
// component runs out before then. The final BFS also rejects disconnections.
bool possibly_hard(const Grid& open, int start, int goal) {
    Grid layers[2]{};
    layers[0][start/S] = 1U << (start%S);
    for (int d = 1; d <= min_vertices-2; ++d) {
        const Grid& old = layers[(d-1)&1];
        Grid& next = layers[d&1];
        uint32_t change = 0;
        for (int r = 1; r <= N; ++r) {
            const uint32_t b = old[r];
            next[r] = (old[r-1] | old[r+1] | b | (b << 1) | (b >> 1)) & open[r];
            change |= next[r] ^ b;
        }
        if (!change || contains(next, goal)) return false;
    }
    return true;
}

int flat(int v) { return (v/S - 1)*N + v%S - 1; }

struct Row {
    uint64_t attempt;
    Grid open;
    std::string question, answer;
    int rating;
};

void sample(uint64_t key, uint64_t attempt, std::vector<Row>& found) {
    Random rng{mix(key + attempt)};
    const Grid open = draw_grid(rng);
    const int start = endpoint(open, 0, rng);
    const int goal = endpoint(open, start, rng);
    if (!start || !goal || !possibly_hard(open, start, goal)) return;

    // First discovery in a FIFO search with these ordered neighbors chooses
    // the lexicographically earliest shortest sequence of moves.
    std::array<int, S*S> parent{};
    std::array<int, N*N> queue;
    queue[0] = parent[start] = start;
    int size = 1;
    for (int i = 0; i < size && !parent[goal]; ++i) {
        const int v = queue[i];
        for (int step : {S, -1, 1, -S}) {  // D, L, R, U
            const int w = v + step;
            if (!parent[w] && contains(open, w)) {
                parent[w] = v;
                queue[size++] = w;
            }
        }
    }
    if (!parent[goal]) return;
    std::string question(N*N, '#');
    // Unreached open cells, including disconnected regions, remain open.
    for (int v = 0; v < S*S; ++v)
        if (contains(open, v)) question[flat(v)] = ' ';
    question[flat(start)] = 'S';
    question[flat(goal)] = 'G';
    std::string answer = question;
    int rating = 2;
    for (int v = parent[goal]; v != start; v = parent[v]) {
        answer[flat(v)] = 'o';
        ++rating;
    }
    if (rating >= min_vertices) found.push_back({attempt, open, question, answer, rating});
}

// Retain the original orientation for output. Use the least transformed wall
// mask solely for rejecting a repeat, even if its endpoints would differ.
Grid topology(const Grid& grid) {
    Grid key = grid;
    for (int k = 1; k < 8; ++k) {
        Grid image{};
        for (int i = 1; i <= N; ++i) {
            for (int j = 1; j <= N; ++j) {
                if (!contains(grid, i*S+j)) continue;
                int r = (k & 1) ? S-1-i : i;
                int c = (k & 2) ? S-1-j : j;
                if (k & 4) std::swap(r, c);
                image[r] |= 1U << c;
            }
        }
        if (image < key) key = image;
    }
    return key;
}

uint64_t number(const std::string& text) {
    uint64_t n;
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Expected unsigned decimal integer");
    return n;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("Usage: generate SEED ROWS WORKERS > mazes.csv");
    const uint64_t seed = number(argv[1]), count = number(argv[2]), workers = number(argv[3]);
    if (!count || !workers || workers > 256)
        throw std::invalid_argument("Expected positive rows and 1 to 256 workers");
    const auto begin = std::chrono::steady_clock::now();
    const uint64_t key = mix(seed);
    constexpr uint64_t block = 8192;
    std::set<Grid> seen;
    uint64_t attempts = 0;
    std::cout << "source,question,answer,rating\n";
    for (uint64_t first = 0; seen.size() < count; first += block*workers) {
        std::vector<std::vector<Row>> results(workers);
        std::vector<std::thread> threads;
        for (uint64_t w = 0; w < workers; ++w) {
            threads.emplace_back([&, w] {
                for (uint64_t i = 0; i < block; ++i)
                    sample(key, first + w*block + i, results[w]);
            });
        }
        for (auto& thread : threads) thread.join();
        // Consume blocks in attempt order, regardless of completion order.
        for (const auto& rows : results) {
            for (const auto& row : rows) {
                if (seen.size() == count) break;
                if (!seen.insert(topology(row.open)).second) continue;
                std::cout << ',' << row.question << ',' << row.answer << ',' << row.rating << '\n';
                attempts = row.attempt + 1;
            }
        }
    }
    if (!std::cout.flush()) throw std::runtime_error("CSV write failed");
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begin;
    std::cerr << "seed=" << seed << " rows=" << count << " workers=" << workers
              << " attempts_to_last=" << attempts << " seconds=" << elapsed.count() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
