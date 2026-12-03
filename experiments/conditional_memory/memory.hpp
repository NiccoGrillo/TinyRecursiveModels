// Charged propagation of Sudoku units plus a fixed-size conditional clause store.
#pragma once
#include "../proof_by_cases/propagation.hpp"
#include <cmath>

constexpr int UNIT_TICKS=8;
constexpr int INSPECT_BOARD=81;
constexpr int MAX_CLAUSES=64;
constexpr int MAX_ADMIT=16;

int cell_of(int lit) { return (std::abs(lit)-1)/9; }
int mask_of(int lit) { return 1<<((std::abs(lit)-1)%9); }

int truth(const State& state,int lit) {
    const int domain=state.mask[cell_of(lit)];
    const int mask=mask_of(lit);
    const int value=!(domain&mask) ? -1 : domain==mask ? 1 : 0;
    return lit>0 ? value : -value;
}

void force(State& state,int lit) {
    state.restrict(cell_of(lit),lit>0 ? mask_of(lit) : ALL^mask_of(lit));
}

struct Clause {
    int a,b,source;
};

struct Memory {
    std::vector<Clause> clauses;
    std::array<std::vector<int>,CELLS> indexed;

    bool has(int a,int b) const {
        return std::any_of(clauses.begin(),clauses.end(),[&](Clause c){return a==c.a && b==c.b;});
    }

    void add(Clause clause) {
        if (clauses.size()==MAX_CLAUSES) clauses.erase(clauses.begin());
        clauses.push_back(clause);
    }

    void reindex() {
        for (auto& q : indexed) q.clear();
        for (int index=0; index<static_cast<int>(clauses.size()); ++index) {
            indexed[cell_of(clauses[index].a)].push_back(index);
            indexed[cell_of(clauses[index].b)].push_back(index);
        }
    }

    Memory without(int source) const {
        Memory out;
        for (Clause c : clauses) if (c.source!=source) out.clauses.push_back(c);
        out.reindex();
        return out;
    }
};

struct Progress {
    int ticks=0, scans=0, checked=0, fired=0;
};

struct Propagator {
    State state;
    std::deque<int> rule_queue;
    std::bitset<MAX_CLAUSES> scheduled;
    Progress progress;
    bool choose_clause=false;

    Propagator(State base,const Memory& memory,bool seed_all=false) : state(std::move(base)) {
        if (seed_all) {
            for (int i=0; i<static_cast<int>(memory.clauses.size()); ++i) schedule(i);
        }
        schedule_changes(memory);
    }

    void schedule(int i) {
        if (!scheduled[i]) {
            rule_queue.push_back(i);
            scheduled[i]=true;
        }
    }

    void schedule_changes(const Memory& memory) {
        if (state.changed.none()) return;
        if (!memory.clauses.empty()) {
            for (int cell=0; cell<CELLS; ++cell) {
                if (state.changed[cell]) for (int i : memory.indexed[cell]) schedule(i);
            }
        }
        state.changed.reset();
    }

    bool step(const Memory& memory,int remaining) {
        if (state.conflict || remaining==0) return false;
        if (state.ready() && remaining>=UNIT_TICKS && (!choose_clause || rule_queue.empty())) {
            state.step();
            progress.ticks+=UNIT_TICKS;
            ++progress.scans;
            choose_clause=true;
        } else if (!rule_queue.empty()) {
            const int i=rule_queue.front();
            rule_queue.pop_front();
            scheduled[i]=false;
            const Clause c=memory.clauses[i];
            const int a=truth(state,c.a),b=truth(state,c.b);
            if (a==-1 && b==-1) {
                state.conflict=true;
                ++progress.fired;
            } else if (a==-1 && b==0) {
                force(state,c.b);
                ++progress.fired;
            } else if (b==-1 && a==0) {
                force(state,c.a);
                ++progress.fired;
            }
            ++progress.ticks;
            ++progress.checked;
            choose_clause=false;
        } else {
            return false;
        }
        schedule_changes(memory);
        return true;
    }

    void run(const Memory& memory,int cap) {
        while (step(memory,cap-progress.ticks)) {}
    }

    bool done() const { return state.conflict || (!state.ready() && rule_queue.empty()); }
};

int publish(Memory& memory,const State& parent,const State& child,int assumed,int source,
            const std::bitset<CELLS>& query_cells,int tick_cap) {
    if (child.conflict || truth(parent,assumed)!=0 || tick_cap<=INSPECT_BOARD) return 0;
    std::vector<std::pair<std::array<int,3>,Clause>> offers;
    const int pivot=cell_of(assumed);
    const bool peer_implication=assumed>0;
    for (int cell=0; cell<CELLS; ++cell) {
        if (cell==pivot) continue;
        int before=parent.mask[cell],after=child.mask[cell]&before;
        if (!after || before==after) continue;
        for (int d=0; d<9; ++d) {
            const int bit=1<<d;
            if (!(before&bit) || ((after&bit) && after!=bit)) continue;
            const bool positive=after==bit;
            const int implied=(positive ? 1 : -1)*(9*cell+d+1);
            if (peer_implication && !positive && mask_of(assumed)==bit) {
                const auto& linked=PEERS[pivot];
                if (std::find(linked.begin(),linked.end(),cell)!=linked.end()) continue;
            }
            const int a=std::min(-assumed,implied),b=std::max(-assumed,implied);
            if (memory.has(a,b)) continue;
            offers.push_back({{!query_cells[cell],!positive,9*cell+d},{a,b,source}});
        }
    }
    std::sort(offers.begin(),offers.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    const int take=std::min({static_cast<int>(offers.size()),MAX_ADMIT,tick_cap-INSPECT_BOARD});
    for (int i=0; i<take; ++i) memory.add(offers[i].second);
    if (take) memory.reindex();
    return INSPECT_BOARD+take;
}
