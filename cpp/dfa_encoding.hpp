// Incremental CNF encoding of "a DFA with a given number of states into which the tree maps".
#pragma once

#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "cadical.hpp"
#include "observation_tree.hpp"

namespace lsharp_square {

// A complete DFA with initial state 0.
struct Hypothesis {
    std::vector<std::vector<int>> transitions;  // Target per state and letter.
    std::vector<bool> accepting;

    int size() const { return static_cast<int>(accepting.size()); }
};

// One encoding serves all hypothesis searches for a fixed number of states and a fixed basis. Each
// search only adds clauses for what is new in the tree, so the solver keeps what it learned. This is
// sound because known outputs never change and nodes that are apart stay apart.
//
// Variables:
//   map(u, s)       informative node u maps to state s, for the states allowed when u was added;
//   delta(s, a, t)  the a-transition of state s goes to state t;
//   accepting(s)    state s is accepting;
//   and auxiliary variables of the at-most-one, value precedence and signature constraints.
//
// State i < |basis| is the state of basis node i. The other states are numbered by value
// precedence: a node may only map to state s if an earlier node maps to s - 1. Any DFA can be
// renumbered this way, so this only removes symmetric solutions.
//
// Signatures are redundant: sig(s, w) is the output of state s after the suffix w. Nodes with
// different outputs after some suffix then exclude each other from a state by unit propagation,
// without the transitions along the suffix being fixed. sig(s, w) is only created once nodes with
// both outputs after w may map to s, since it cannot cause any propagation before.
//
// With `single_accepting_sink`, only DFAs with exactly one accepting state, which has a self-loop for
// every letter, are considered.
class DfaEncoding {
public:
    // Runs the solver and returns its result, so that the host can prepare for a long call.
    using Solve = std::function<int(CaDiCaL::Solver&)>;

    DfaEncoding(const ObservationTree& tree, const std::vector<int>& basis, int number_of_states,
                bool single_accepting_sink);
    DfaEncoding(const DfaEncoding&) = delete;
    DfaEncoding& operator=(const DfaEncoding&) = delete;

    // Search a DFA that is consistent with everything observed so far, preferably one that is similar
    // to `hint`, a DFA with at most as many states that was found for the same basis.
    std::optional<Hypothesis> search(const Solve& solve, const std::optional<Hypothesis>& hint);

private:
    struct Signature {  // Of one suffix.
        explicit Signature(int states) : rejecting(states), accepting(states), variables(states) {}

        std::vector<std::pair<int, int>> occurrences;  // Nodes with a known output after it, and its sign.
        std::vector<bool> rejecting, accepting;        // States that nodes with that output may map to.
        std::vector<int> variables;                    // Per state, or 0.
    };
    struct UsedVariable {  // Some node up to `position` in the precedence order maps to `state`.
        int variable, state, position;
    };

    // Add the clauses for everything observed since the previous call.
    void update();
    // Steer the solver towards the hint; needs an updated encoding.
    void suggest(const Hypothesis& hint);
    // Read the DFA from the solver's satisfying assignment.
    Hypothesis decode();

    int new_variable() { return ++variable_count_; }
    std::vector<int> new_variables(int count);
    void add_exactly_one(const std::vector<int>& literals);

    const std::vector<int>& transition(int state, int letter) const {
        return transitions_[static_cast<std::size_t>(state) * tree_.alphabet_size() + letter];
    }
    bool is_allowed(int node, int state) const;
    void exclude_states(int node);
    void add_node(int node);
    void add_edge_to(int node);
    void add_output(int node);
    void extend_signature(Signature& signature);

    CaDiCaL::Solver solver_;
    const ObservationTree& tree_;
    const std::vector<int> basis_;
    IndexSet basis_set_;
    const int states_;
    int variable_count_ = 0;

    std::vector<std::vector<int>> transitions_;  // delta(s, a, t) at [s * alphabet_size + a][t].
    std::vector<int> outputs_;                   // accepting(s).
    std::vector<std::vector<int>> mapping_;      // Per node: map(u, s) per state, or 0 if not allowed.
    std::vector<std::vector<bool>> excluded_;    // Per node: states excluded after it was added.
    std::vector<int> nodes_;                     // Encoded nodes in precedence order.
    std::size_t encoded_known_ = 0;              // Number of known nodes encoded so far.
    std::vector<Signature> signatures_;          // Per suffix of the tree.
    std::vector<int> used_;                      // Per state: the latest "some node maps to it", or 0.
    std::vector<UsedVariable> used_variables_;
};

}  // namespace lsharp_square
