#include "memory.hpp"
#include <fstream>
#include <memory>

constexpr int QUESTIONS=16;
constexpr int FEATURES=8;
constexpr int WIDTH=16;
constexpr int PRIMARY=12288;
constexpr int PROBE_CAP=336;
const std::array<int,3> BUDGETS={4096,PRIMARY,32768};

struct Accounting {
    int ticks=0, scans=0, checked=0, fired=0, admitted=0;
    int audit_supported=0, strict_both=0, one_sided=0;

    void add(Progress p) {
        ticks+=p.ticks;
        scans+=p.scans;
        checked+=p.checked;
        fired+=p.fired;
    }
};

enum class Policy { Root, Direct, SerialMemory, PairedCommon, PairedMemory, LearnedMemory, LearnedCommon };

struct Outcome {
    State parent;
    Accounting cost;
};

std::vector<Literal> rank_pivots(const State& root) {
    std::vector<std::pair<std::array<int,5>,Literal>> ranked;
    for (int cell=0; cell<CELLS; ++cell) {
        const int width=bits(root.mask[cell]);
        if (width<2) continue;
        int peers=0;
        for (int other : PEERS[cell]) peers+=bits(root.mask[other])>1;
        for (int bit=1; bit<=ALL; bit*=2) {
            if (!(root.mask[cell]&bit)) continue;
            int support=0;
            for (int other : PEERS[cell]) support+=bits(root.mask[other])>1 && (root.mask[other]&bit);
            ranked.push_back({{width,-support,-peers,cell,bit},{cell,bit}});
            if (width==2) break;
        }
    }
    std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    std::vector<Literal> out;
    for (const auto& entry : ranked) out.push_back(entry.second);
    return out;
}

std::array<double,FEATURES> features(const State& root,Literal pivot,
                                    const std::vector<int>& queries) {
    const auto& peers=PEERS[pivot.cell];
    double support=0,density=0,binary=0,excess=0;
    for (int cell : peers) {
        int n=bits(root.mask[cell]);
        density+=n>1;
        support+=n>1 && (root.mask[cell]&pivot.bit);
        binary+=n==2;
        excess+=n-1;
    }
    double same_cell=0,peer_query=0,peer_bit=0;
    for (int q : queries) {
        if (truth(root,q)) continue;
        same_cell+=cell_of(q)==pivot.cell;
        if (std::find(peers.begin(),peers.end(),cell_of(q))!=peers.end()) {
            ++peer_query;
            peer_bit+=mask_of(q)==pivot.bit;
        }
    }
    return {bits(root.mask[pivot.cell])/9.,support/20.,density/20.,
            same_cell,peer_query/16.,peer_bit/16.,binary/20.,excess/160.};
}

struct Model {
    std::array<std::array<double,WIDTH>,FEATURES> input{};
    std::array<double,WIDTH> bias{},output{};
    double offset=0;

    explicit Model(const char* filename) {
        std::ifstream stream(filename);
        for (auto& row : input) for (double& w : row) stream>>w;
        for (double& b : bias) stream>>b;
        for (double& w : output) stream>>w;
        if (!(stream>>offset)) throw std::invalid_argument("missing frozen ranker weights");
    }

    double score(const std::array<double,FEATURES>& x) const {
        double prediction=offset;
        for (int j=0; j<WIDTH; ++j) {
            double z=bias[j];
            for (int i=0; i<FEATURES; ++i) z+=input[i][j]*x[i];
            prediction+=std::tanh(z)*output[j];
        }
        return prediction;
    }
};

void settle(State& root,const Memory& memory,Accounting& cost,int cap,bool all_rules) {
    Propagator prop(root,memory,all_rules);
    prop.run(memory,cap-cost.ticks);
    cost.add(prop.progress);
    root=std::move(prop.state);
    if (root.conflict) throw std::logic_error("contradictory global proof state");
}

void save(Memory& memory,const State& root,const State& child,int assumed,int source,
          const std::bitset<CELLS>& query_cells,Accounting& cost,int cap) {
    const auto before=memory.clauses.size();
    const auto charge=publish(memory,root,child,assumed,source,query_cells,cap-cost.ticks);
    cost.admitted+=std::max(0,charge-INSPECT_BOARD);
    cost.ticks+=charge;
    if (memory.clauses.size()<before) throw std::logic_error("unexpected deletion");
}

void pair_probe(State& root,Memory& memory,Accounting& cost,int cap,int pivot,int source,
                const std::bitset<CELLS>& query_cells,bool cache,bool interleave) {
    const int each=std::min(PROBE_CAP,(cap-cost.ticks-INSPECT_BOARD)/2);
    if (each<UNIT_TICKS) return;
    State a=root,b=root;
    force(a,pivot);
    force(b,-pivot);
    Propagator left(std::move(a),memory),right(std::move(b),memory);
    if (interleave) {
        bool any=true;
        while (any) {
            const bool one=left.step(memory,each-left.progress.ticks);
            const bool two=right.step(memory,each-right.progress.ticks);
            any=one || two;
        }
    } else {
        left.run(memory,each);
        right.run(memory,each);
    }
    cost.add(left.progress);
    cost.add(right.progress);
    if (left.state.conflict && right.state.conflict) throw std::logic_error("exhaustive pair refuted");
    for (int cell=0; cell<CELLS; ++cell) {
        const int joined=left.state.conflict ? right.state.mask[cell] :
                         right.state.conflict ? left.state.mask[cell] :
                         left.state.mask[cell] | right.state.mask[cell];
        root.restrict(cell,joined);
    }
    cost.ticks+=INSPECT_BOARD;
    const int before=cost.admitted;
    if (cache) {
        save(memory,root,left.state,pivot,source,query_cells,cost,cap);
        save(memory,root,right.state,-pivot,-source,query_cells,cost,cap);
    }
    settle(root,memory,cost,cap,before!=cost.admitted);
}

bool replay_refutation(const State& root,int assumed,const Memory& mem,int allowance) {
    State copy=root;
    force(copy,assumed);
    Propagator prop(std::move(copy),mem);
    prop.run(mem,allowance);
    return prop.state.conflict;
}

void measure_dependence(const State& root,int assumed,const Memory& memory,int allowance,
                        Accounting& totals) {
    bool one_sided=false;
    for (int pair=1; pair<=2; ++pair) {
        const bool l=std::any_of(memory.clauses.begin(),memory.clauses.end(),
                                 [=](Clause c){return c.source==pair;});
        const bool r=std::any_of(memory.clauses.begin(),memory.clauses.end(),
                                 [=](Clause c){return c.source==-pair;});
        if (!l || !r) continue;
        ++totals.audit_supported;
        const bool without_left=replay_refutation(root,assumed,memory.without(pair),allowance);
        const bool without_right=replay_refutation(root,assumed,memory.without(-pair),allowance);
        if (!without_left && !without_right) { ++totals.strict_both; return; }
        one_sided |= without_left!=without_right;
    }
    if (one_sided) ++totals.one_sided;
}

int count_certified(const State& root,const std::vector<int>& queries) {
    return std::count_if(queries.begin(),queries.end(),[&](int x){return truth(root,x)!=0;});
}

Outcome solve(State start,const std::vector<int>& queries,int cap,Policy policy,int first,
              bool interleave=false,bool intervention=false) {
    Outcome out{std::move(start),{}};
    auto& root=out.parent;
    auto& cost=out.cost;
    if (policy==Policy::Root || count_certified(root,queries)==QUESTIONS) return out;
    const bool store=policy==Policy::SerialMemory || policy==Policy::PairedMemory || policy==Policy::LearnedMemory;
    const bool pair=policy==Policy::PairedMemory || policy==Policy::PairedCommon || policy==Policy::LearnedMemory || policy==Policy::LearnedCommon;
    Memory memory;
    std::bitset<CELLS> query_cells;
    for (int q : queries) query_cells[cell_of(q)]=true;
    if (pair) {
        int last=0;
        for (int i=1; i<=2; ++i) {
            const auto pivots=rank_pivots(root);
            int x=0;
            if (i==1 && first) x=first;
            else {
                for (Literal p : pivots) if (p.id()+1!=last) { x=p.id()+1; break; }
            }
            if (!x || truth(root,x)!=0) break;
            pair_probe(root,memory,cost,cap,x,i,query_cells,store,interleave);
            last=x;
        }
    }
    for (int pass=0; cost.ticks<cap; ++pass) {
        const int allowance=PROBE_CAP*(1<<std::min(pass,3));
        const int before=cost.ticks;
        for (int q : queries) {
            if (cost.ticks>=cap) break;
            if (truth(root,q)) continue;
            const int assumed=pass%2==0 ? q : -q;
            State child=root;
            force(child,assumed);
            Propagator probe(std::move(child),memory);
            const int local=std::min(allowance,cap-cost.ticks);
            probe.run(memory,local);
            cost.add(probe.progress);
            const int admitted=cost.admitted;
            if (probe.state.conflict) {
                if (intervention && probe.progress.fired) measure_dependence(root,assumed,memory,local,cost);
                force(root,-assumed);
            } else if (store) {
                save(memory,root,probe.state,assumed,0,query_cells,cost,cap);
            }
            settle(root,memory,cost,cap,cost.admitted!=admitted);
        }
        if (before==cost.ticks) break;
    }
    return out;
}

std::pair<State,std::vector<int>> setup(const std::string& board,const std::array<int,CELLS>& ordering,
                                        const std::array<unsigned,CELLS>& seed,int& work) {
    State root;
    std::vector<int> blank;
    for (int i=0; i<CELLS; ++i) {
        int d=board[i]-'0';
        if (d<0 || d>9) throw std::invalid_argument("invalid puzzle digit");
        if (d) root.restrict(i,1<<(d-1)); else blank.push_back(i);
    }
    for (int j=0; j<UNIT_COUNT; ++j) root.enqueue(j);
    work=root.run(std::numeric_limits<int>::max());
    root.changed.reset();
    if (root.conflict || blank.size()<QUESTIONS) throw std::invalid_argument("invalid query parent");
    std::sort(blank.begin(),blank.end(),[&](int a,int b){
        return std::tuple(single(root.mask[a]),ordering[a],a)<std::tuple(single(root.mask[b]),ordering[b],b);
    });
    std::vector<int> queries;
    for (int k=0; k<QUESTIONS; ++k) {
        const int cell=blank[k],mask=single(root.mask[cell]) ? ALL : root.mask[cell];
        std::vector<int> ds;
        for (int d=0; d<9; ++d) if (mask&(1<<d)) ds.push_back(d);
        queries.push_back(9*cell+ds[seed[cell]%ds.size()]+1);
    }
    return {root,queries};
}

void output(const Outcome& o,const std::vector<int>& queries) {
    std::cout<<' '<<o.cost.ticks<<' '<<o.cost.scans<<' '<<o.cost.checked<<' '<<o.cost.fired
             <<' '<<o.cost.admitted<<' '<<o.cost.audit_supported<<' '<<o.cost.strict_both<<' '<<o.cost.one_sided;
    for (int q : queries) std::cout<<' '<<truth(o.parent,q);
}

void evaluate(const State& root,const std::vector<int>& queries,int root_work,const Model* learner,
              int timing_policy,int label_budget=PRIMARY,bool label_memory=true) {
    auto choices=timing_policy>=0 && timing_policy!=5 && timing_policy!=6 ? std::vector<Literal>{} : rank_pivots(root);
    choices.resize(std::min<std::size_t>(16,choices.size()));
    if (!learner) {
        std::cout<<choices.size();
        for (Literal x : choices) {
            for (double f : features(root,x,queries)) std::cout<<' '<<f;
            std::cout<<' '<<count_certified(solve(root,queries,label_budget,label_memory?Policy::PairedMemory:Policy::PairedCommon,x.id()+1).parent,queries);
        }
        std::cout<<'\n';
        return;
    }
    int first=0;
    if (!choices.empty()) {
        first=std::max_element(choices.begin(),choices.end(),[&](Literal a,Literal b){
            return learner->score(features(root,a,queries))<learner->score(features(root,b,queries));
        })->id()+1;
    }
    if (timing_policy>=0) {
        // The dedicated timing path applies only one policy and excludes offline interventions.
        const auto p=static_cast<Policy>(timing_policy);
        const auto o=solve(root,queries,PRIMARY,p,(p==Policy::LearnedMemory || p==Policy::LearnedCommon)?first:0);
        std::cout<<count_certified(o.parent,queries)<<'\n';
        return;
    }
    std::cout<<root_work<<' '<<first;
    for (int x : queries) std::cout<<' '<<x;
    for (int cap : BUDGETS) {
        for (Policy p : {Policy::Root,Policy::Direct,Policy::SerialMemory,
                         Policy::PairedCommon,Policy::PairedMemory,Policy::LearnedMemory,Policy::LearnedCommon}) {
            const auto r=solve(root,queries,cap,p,(p==Policy::LearnedMemory || p==Policy::LearnedCommon)?first:0,false,
                               cap==PRIMARY && (p==Policy::PairedMemory || p==Policy::LearnedMemory));
            if (p==Policy::PairedMemory || p==Policy::LearnedMemory) {
                const auto twin=solve(root,queries,cap,p,(p==Policy::LearnedMemory || p==Policy::LearnedCommon)?first:0,true);
                if (r.parent.mask!=twin.parent.mask || r.cost.ticks!=twin.cost.ticks ||
                    r.cost.fired!=twin.cost.fired || r.cost.admitted!=twin.cost.admitted) {
                    throw std::logic_error("identical paired schedules diverged");
                }
            }
            output(r,queries);
        }
    }
    std::cout<<'\n';
}

int main(int argc,char** argv) {
    if (argc<2 || argc>4) throw std::invalid_argument("use labels or evaluate WEIGHTS [POLICY]");
    const bool is_fit=std::string(argv[1])=="labels";
    if ((is_fit && argc!=2 && argc!=4) || (!is_fit && (std::string(argv[1])!="evaluate" || argc<3)))
        throw std::invalid_argument("invalid workload entry point");
    const auto learner=is_fit ? std::unique_ptr<Model>{} : std::make_unique<Model>(argv[2]);
    const int timing=!is_fit && argc==4 ? std::stoi(argv[3]) : -1;
    const int label_budget=is_fit && argc==4 ? std::stoi(argv[2]) : PRIMARY;
    const bool label_memory=!is_fit || argc!=4 || std::stoi(argv[3])==1;
    if (label_budget<=0) throw std::invalid_argument("invalid retrospective cap");
    if (timing<-1 || timing>6) throw std::invalid_argument("invalid timing policy");
    std::cout.precision(17);
    std::string text;
    while (std::cin>>text) {
        if (text.size()!=CELLS) throw std::invalid_argument("expected 81 digits");
        std::array<int,CELLS> order{};
        std::array<unsigned,CELLS> seed{};
        for (int i=0; i<CELLS; ++i) {
            if (!(std::cin>>order[i]>>seed[i])) throw std::invalid_argument("missing query seed");
        }
        int work=0;
        auto [root,queries]=setup(text,order,seed,work);
        evaluate(root,queries,work,learner.get(),timing,label_budget,label_memory);
    }
}
