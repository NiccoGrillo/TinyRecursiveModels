// Full-input Sudoku propagation and retrospective one-pivot opportunity audit.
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
constexpr int DIRECT = 0;
constexpr int BALANCED = 1;
constexpr int LOOKAHEAD = 2;
constexpr int HYBRID = 3;
constexpr int ORACLE = 4;
constexpr int SEPARATE = 5;
constexpr int SEPARATE_ORACLE = 6;
constexpr int POLICIES = 7;
const std::array<int,3> CAPS = {64,192,512};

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

struct Result {
    int verdict = 0;
    int work = 0;
    int pivot = -1;
    int route = 0;
};

int certificate(const State& s, Literal q) {
    if (s.conflict) throw std::logic_error("certificate requested from a contradictory parent");
    if (!(s.mask[q.cell] & q.bit)) return -1;
    return s.mask[q.cell]==q.bit ? 1 : 0;
}

std::vector<Literal> candidates(const State& root, bool ranked) {
    auto order = std::vector<std::pair<std::array<int,5>,Literal>>{};
    for (int cell=0; cell<CELLS; ++cell) {
        const int domain = bits(root.mask[cell]);
        if (domain<2) continue;
        int peer_count = 0;
        if (ranked) {
            for (int other : PEERS[cell]) peer_count += bits(root.mask[other])>1;
        }
        for (int b=1; b<=ALL; b*=2) {
            if (!(root.mask[cell] & b)) continue;
            int support = 0;
            if (ranked) {
                for (int other : PEERS[cell]) {
                    support += bits(root.mask[other])>1 && (root.mask[other]&b);
                }
            }
            order.push_back({{domain,-support,-peer_count,cell,b},{cell,b}});
            if (domain==2) break;
        }
    }
    if (ranked) {
        std::sort(order.begin(),order.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    }
    std::vector<Literal> out;
    for (const auto& item : order) out.push_back(item.second);
    return out;
}

std::pair<State,State> assume(const State& root, Literal x) {
    State positive=root,negative=root;
    positive.restrict(x.cell,x.bit);
    negative.restrict(x.cell,ALL^x.bit);
    return {positive,negative};
}

int agreeable(const State& a, const State& b, Literal q) {
    if (a.conflict && b.conflict) throw std::logic_error("both exhaustive cases contradicted");
    if (a.conflict) return certificate(b,q);
    if (b.conflict) return certificate(a,q);
    const int left = certificate(a,q);
    return left==certificate(b,q) ? left : 0;
}

int alternating(State& a, State& b, int budget, bool stop_on_conflict) {
    int work=0;
    while (work<budget && (a.ready() || b.ready())) {
        if (a.ready()) {
            a.step();
            ++work;
        }
        if (stop_on_conflict && a.conflict) break;
        if (work<budget && b.ready()) {
            b.step();
            ++work;
        }
        if (stop_on_conflict && b.conflict) break;
    }
    return work;
}

Result test_direct(const State& root, Literal q, int budget, bool balanced) {
    auto [a,b] = assume(root,q);
    const int cost=balanced ? alternating(a,b,budget,true) : a.run(budget);
    return {a.conflict ? -1 : b.conflict ? 1 : 0,cost,q.id(),0};
}

struct Split {
    State merged;
    State before;
    State positive;
    State negative;
    std::array<int,CELLS> a_before;
    std::array<int,CELLS> b_before;
    bool refuted;
    int branch_work;
    int merged_work;
    int separate_work;
};

Split trial(const State& root, Literal x, int budget, bool no_write_control) {
    auto [a,b]=assume(root,x);
    const int ca=a.run(budget/3);
    const int cb=b.run(budget/3);
    if (a.conflict && b.conflict) throw std::logic_error("both exhaustive cases contradicted");
    State joined=root;
    int cost=ca+cb;
    if (budget-cost>=MERGE_COST) {
        for (int cell=0; cell<CELLS; ++cell) {
            const int mask = a.conflict ? b.mask[cell] : b.conflict ? a.mask[cell]
                                      : a.mask[cell] | b.mask[cell];
            joined.restrict(cell,mask);
        }
        cost+=MERGE_COST;
    }
    State before=joined;
    auto a_before=a.mask,b_before=b.mask;
    bool refuted=a.conflict || b.conflict;
    cost+=joined.run(budget-cost);
    const int alternate = no_write_control ? alternating(a,b,budget-ca-cb,false) : 0;
    return {joined,before,a,b,a_before,b_before,refuted,ca+cb,cost,ca+cb+alternate};
}

Result iterative(const State& start, Literal q, int cap) {
    State root=start;
    int work=0;
    int previous=-1;
    int last=-1;
    std::bitset<CELLS*9> attempted;
    while (cap-work>=18) {
        const auto pivots=candidates(root,true);
        bool ran=false;
        for (Literal x : pivots) {
            if (attempted[x.id()]) continue;
            const auto split=trial(root,x,std::min(48,cap-work),false);
            work+=split.merged_work;
            last=x.id();
            const int cert=certificate(split.merged,q);
            if (cert) return {cert,work,last,0};
            const bool changed = split.merged.mask!=root.mask;
            root=split.merged;
            if (changed) attempted.reset();
            attempted[x.id()]=true;
            previous=last;
            ran=true;
            break;
        }
        if (!ran) break;
    }
    return {certificate(root,q),work,previous,0};
}

void write_result(const Result& r) {
    std::cout<<' '<<r.verdict<<' '<<r.work<<' '<<r.pivot<<' '<<r.route;
}

void audit(const std::string& board,const std::array<int,CELLS>& cell_key,
           const std::array<unsigned,CELLS>& digit_key) {
    State root;
    for (int i=0; i<CELLS; ++i) {
        const int d=board[i]-'0';
        if (d<0 || d>9) throw std::invalid_argument("invalid grid");
        if (d) root.restrict(i,1<<(d-1));
    }
    for (int unit=0; unit<UNIT_COUNT; ++unit) root.enqueue(unit);
    const int root_work=root.run(std::numeric_limits<int>::max());
    if (root.conflict) throw std::logic_error("supplied Sudoku contradicted propagated constraints");
    std::vector<int> cells;
    for (int i=0; i<CELLS; ++i) if (board[i]=='0') cells.push_back(i);
    if (cells.size()<8) throw std::invalid_argument("need eight originally blank cells");
    std::sort(cells.begin(),cells.end(),[&](int a,int b) {
        return std::tuple(single(root.mask[a]),cell_key[a],a)<std::tuple(single(root.mask[b]),cell_key[b],b);
    });
    std::vector<Literal> queries;
    for (int k=0; k<8; ++k) {
        const int cell=cells[k];
        const int family=single(root.mask[cell])?ALL:root.mask[cell];
        std::vector<int> digits;
        for (int b=1; b<=ALL; b*=2) if (family&b) digits.push_back(b);
        queries.push_back({cell,digits[digit_key[cell]%digits.size()]});
    }
    const auto pivots=candidates(root,false);
    std::cout<<root_work<<' '<<pivots.size();
    for (const auto& q : queries) std::cout<<' '<<q.id()<<' '<<certificate(root,q);
    for (int budget : CAPS) {
        std::array<std::array<Result,POLICIES>,8> outcomes{};
        for (int j=0;j<8;++j) {
            const auto q=queries[j];
            const int initial=certificate(root,q);
            if (initial) {
                for (auto& method : outcomes[j]) method.verdict=initial;
                continue;
            }
            outcomes[j][DIRECT]=test_direct(root,q,budget,false);
            outcomes[j][BALANCED]=test_direct(root,q,budget,true);
            outcomes[j][LOOKAHEAD]=iterative(root,q,budget);
            auto first=test_direct(root,q,budget/3,true);
            if (!first.verdict) {
                auto rest=iterative(root,q,budget-first.work);
                rest.work+=first.work;
                first=rest;
            }
            outcomes[j][HYBRID]=first;
        }
        std::uint64_t exhaustive_work=0;
        if (certificate(root,queries.front())==0) {
            for (const auto x : pivots) {
                const auto s=trial(root,x,budget,true);
                exhaustive_work += s.merged_work + s.separate_work - s.branch_work;
                for (int j=0;j<8;++j) {
                    const auto q=queries[j];
                    if (certificate(root,q)) continue;
                    const int combined=certificate(s.merged,q);
                    const int separate=agreeable(s.positive,s.negative,q);
                    const int ma=s.a_before[q.cell], mb=s.b_before[q.cell];
                    const bool neither=(ma&q.bit) && (mb&q.bit) && ma!=q.bit && mb!=q.bit;
                    const int route=s.refuted ? 3 : certificate(s.before,q) ? 1 : neither ? 2 : 4;
                    auto& best=outcomes[j][ORACLE];
                    if (combined && (!best.verdict || s.merged_work<best.work)) {
                        best={combined,s.merged_work,x.id(),route};
                        outcomes[j][SEPARATE]={separate,s.separate_work,x.id(),0};
                    }
                    auto& sep=outcomes[j][SEPARATE_ORACLE];
                    if (separate && (!sep.verdict || s.separate_work<sep.work)) {
                        sep={separate,s.separate_work,x.id(),0};
                    }
                }
            }
        }
        std::cout<<' '<<exhaustive_work;
        for (const auto& group : outcomes) for (const auto& r : group) write_result(r);
    }
    // Check the fixed-point identity as an offline diagnostic, outside every policy budget.
    int two_closed=0,refuted=0;
    for (Literal x : pivots) {
        auto [a,b] = assume(root,x);
        a.run(std::numeric_limits<int>::max());
        b.run(std::numeric_limits<int>::max());
        if (a.conflict && b.conflict) throw std::logic_error("both exhaustive cases contradicted");
        if (a.conflict || b.conflict) {
            ++refuted;
            continue;
        }
        State combined=root;
        for (int cell=0; cell<CELLS; ++cell) {
            combined.restrict(cell,a.mask[cell] | b.mask[cell]);
        }
        const auto instant=combined.mask;
        combined.run(std::numeric_limits<int>::max());
        if (combined.conflict || combined.mask!=instant) {
            throw std::logic_error("union of two fixed-point domains was not closed");
        }
        ++two_closed;
    }
    std::cout<<' '<<two_closed<<' '<<refuted;
    std::cout<<'\n';
}

int main() {
    std::string board;
    while (std::cin>>board) {
        if (board.size()!=CELLS) throw std::invalid_argument("expected 81 characters");
        std::array<int,CELLS> keys{};
        std::array<unsigned,CELLS> digits{};
        for (int i=0; i<CELLS; ++i) {
            if (!(std::cin>>keys[i]>>digits[i])) throw std::invalid_argument("missing query keys");
        }
        audit(board,keys,digits);
    }
}
