// Deterministic, puzzle-indexed generation. Randomized exact completion followed
// by greedy clue deletion. Keep a deletion only if a second solution is absent.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
#include <numeric>
#include <vector>

using Board = std::array<int, 81>;
struct Puzzle {
    Board board{}, answer{};
    unsigned row[9]{}, col[9]{}, box[9]{};
    int nodes=0;
    std::mt19937_64 random;
    explicit Puzzle(uint64_t seed): random(seed) {}
    void flip(int i, int d) {
        row[i/9] ^= 1u<<d;
        col[i%9] ^= 1u<<d;
        box[i/27*3+i%9/3] ^= 1u<<d;
        board[i] ^= d;
    }
    int search(bool make, int left=2) {
        if (++nodes > 500000) return 2;  // reject any uncertified deletion
        unsigned options=0;
        int cell=-1, bound=10;
        for (int i=0;i<81;++i) {
            if (board[i]) continue;
            unsigned avail = 1022u & ~(row[i/9] | col[i%9] | box[i/27*3+i%9/3]);
            int count=__builtin_popcount(avail);
            if (!count) return 0;
            if (count < bound) {
                options=avail; cell=i; bound=count;
                if (count==1) break;
            }
        }
        if (cell<0) return 1;
        int solutions=0;
        while (options) {
            unsigned bits=options;
            if (make) {
                int offset=int(random()%__builtin_popcount(bits));
                while (offset--) bits &= bits-1;
            }
            int d=__builtin_ctz(bits);
            options ^= 1u<<d;
            flip(cell,d);
            int found=search(make,left-solutions);
            if (make && found) return 1;
            flip(cell,d);
            solutions+=found;
            if (solutions>=left) break;
        }
        return solutions;
    }
    void make(int target) {
        for (;;) {
            nodes=0;
            if (!search(true,1) || nodes>=500000) std::abort();
            answer=board;
            Board order;
            std::iota(order.begin(),order.end(),0);
            for (int i=80;i>0;--i) std::swap(order[i],order[random()%(i+1)]);
            int n=81;
            for (int cell: order) {
                int d=answer[cell];
                flip(cell,d);
                nodes=0;
                if (search(false)!=1) flip(cell,d);
                else if (--n==target) return;
            }
            for (int i=0;i<81;++i) if (board[i]) flip(i,board[i]);
        }
    }
};

int main(int argc, char **argv) {
    if (argc!=4) return 2;
    int a=std::stoi(argv[1]), b=std::stoi(argv[2]), workers=std::stoi(argv[3]);
    if (a<0 || b<0 || workers<1 || workers>8 || a>100000 || b>100000) return 2;
    std::vector<std::pair<Board,Board>> rows(a+b);
    std::vector<std::thread> pool;
    for (int j=0;j<workers;++j) pool.emplace_back([&,j] {
        for (int i=j;i<a+b;i+=workers) {
            Puzzle g(0x5ca7a91b35000000ULL+uint64_t(i));
            g.make(i<a ? 24 : 23);
            rows[i]={g.board,g.answer};
        }
    });
    for (auto &worker:pool) worker.join();
    for (const auto &row:rows) {
        for (int d:row.first) std::cout << d;
        std::cout << ' ';
        for (int d:row.second) std::cout << d;
        std::cout << '\n';
    }
}
