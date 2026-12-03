#include "memory.hpp"
#include <cassert>

int main() {
    Memory memory;
    // Pivot is 1, and two later query literals occupy different cells.
    memory.add({-1, 82, 1});
    memory.add({1, 181, -1});
    memory.reindex();
    State start;
    force(start,-82);
    force(start,-181);
    Propagator both(start,memory);
    both.run(memory,3);
    assert(both.state.conflict);
    assert(both.progress.scans==0);
    assert(both.progress.checked==2);
    for (int source : {-1,1}) {
        const auto reduced=memory.without(source);
        Propagator only_one(start,reduced);
        only_one.run(reduced,3);
        assert(!only_one.state.conflict);
        assert(only_one.progress.fired==1);
    }
}
