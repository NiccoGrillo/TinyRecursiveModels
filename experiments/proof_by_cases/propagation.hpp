#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

constexpr int CELLS = 81;
constexpr int UNIT_COUNT = 27;
constexpr int ALL = 511;
constexpr int MERGE_COST = 9;
int bits(int mask) { return __builtin_popcount(static_cast<unsigned>(mask)); }
bool single(int mask) { return mask && ((mask & (mask-1)) == 0); }

std::array<int,3> memberships(int cell) {
    const int row = cell / 9;
    const int col = cell % 9;
    return {row,9+col,18+3*(row/3)+col/3};
}

const auto UNITS = [] {
    std::array<std::array<int,9>,UNIT_COUNT> units{};
    std::array<int,UNIT_COUNT> used{};
    for (int cell=0; cell<CELLS; ++cell) {
        for (int unit : memberships(cell)) units[unit][used[unit]++] = cell;
    }
    return units;
}();

const auto PEERS = [] {
    std::array<std::vector<int>,CELLS> peers{};
    for (int cell=0; cell<CELLS; ++cell) {
        std::bitset<CELLS> seen;
        seen[cell] = true;
        for (int unit : memberships(cell)) {
            for (int other : UNITS[unit]) {
                if (!seen[other]) {
                    peers[cell].push_back(other);
                    seen[other] = true;
                }
            }
        }
    }
    return peers;
}();

struct State {
    std::array<int,CELLS> mask{};
    std::deque<int> queue;
    std::bitset<UNIT_COUNT> pending;
    std::bitset<CELLS> changed;
    bool conflict = false;

    State() { mask.fill(ALL); }

    void enqueue(int unit) {
        if (!pending[unit]) {
            pending[unit] = true;
            queue.push_back(unit);
        }
    }

    void restrict(int cell, int allowed) {
        int update = mask[cell] & allowed;
        if (update == mask[cell]) return;
        mask[cell] = update;
        changed[cell] = true;
        if (!update) conflict = true;
        for (int unit : memberships(cell)) enqueue(unit);
    }

    bool ready() const { return !conflict && !queue.empty(); }

    void step() {
        const int unit = queue.front();
        queue.pop_front();
        pending[unit] = false;
        int fixed = 0;
        for (int cell : UNITS[unit]) {
            if (!single(mask[cell])) continue;
            if (fixed & mask[cell]) {
                conflict = true;
                return;
            }
            fixed |= mask[cell];
        }
        for (int cell : UNITS[unit]) {
            if (!single(mask[cell])) restrict(cell,ALL^fixed);
            if (conflict) return;
        }
        for (int b=1; b<=ALL; b*=2) {
            int location = -1;
            for (int cell : UNITS[unit]) {
                if (!(mask[cell] & b)) continue;
                if (location >= 0) { location = -2; break; }
                location = cell;
            }
            if (location == -1) {
                conflict = true;
                return;
            }
            if (location >= 0) restrict(location,b);
        }
    }

    int run(int limit) {
        int work = 0;
        while (work<limit && ready()) {
            step();
            ++work;
        }
        return work;
    }
};

struct Literal {
    int cell = -1;
    int bit = 0;
    int id() const { return 9*cell + __builtin_ctz(static_cast<unsigned>(bit)); }
};

