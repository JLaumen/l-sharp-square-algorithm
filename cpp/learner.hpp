// The L#-square learner: builds an adequate observation tree and searches consistent hypotheses.
#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "dfa_encoding.hpp"
#include "observation_tree.hpp"

namespace lsharp_square {

struct LearnerStatistics {
    long long rounds = 0;              // Hypothesis searches, including those without a result.
    long long membership_queries = 0;
    long long membership_symbols = 0;  // Total length of the queried words.
    double solver_seconds = 0;         // Encoding and solving.
};

class Learner {
public:
    // Answers a membership query.
    using Membership = std::function<Output(const Word&)>;
    using Solve = DfaEncoding::Solve;

    // With `single_accepting_sink`, hypotheses have exactly one accepting state, which is never left.
    Learner(int alphabet_size, Membership membership, Solve solve, bool assume_prefix_closed,
            bool single_accepting_sink);

    // A smallest DFA (of the requested form) that is consistent with all observations.
    Hypothesis build_hypothesis();
    // Query a word on which the last hypothesis is wrong; throws std::invalid_argument if its output
    // is unknown or was observed before.
    void add_counterexample(const Word& word);

    const LearnerStatistics& statistics() const { return statistics_; }
    const ObservationTree& tree() const { return tree_; }

private:
    Output query(const Word& word);
    int observe_child(int node, const Word& word);

    void extend_basis();
    int find_next_basis_node() const;
    void expand(int node, Word& word, int depth);
    bool identify_frontiers();
    bool identify(int frontier_node);
    bool observe_suffix(int node, const Word& suffix);

    std::optional<Hypothesis> find_hypothesis();

    ObservationTree tree_;
    Membership membership_;
    Solve solve_;
    LearnerStatistics statistics_;
    bool single_accepting_sink_;
    int expansion_depth_;
    std::vector<int> basis_;  // Basis node i is hypothesis state i. The nodes are pairwise apart.
    IndexSet basis_set_;
    int state_bound_ = 1;     // Every consistent DFA has at least this many states.
    std::optional<DfaEncoding> encoding_;        // For the current basis and state bound.
    std::optional<Hypothesis> last_hypothesis_;  // For the current basis.
};

}  // namespace lsharp_square
