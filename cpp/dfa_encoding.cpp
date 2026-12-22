#include "dfa_encoding.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace lsharp_square {

namespace {

constexpr int kNone = ObservationTree::kNone;

// Up to this many literals, at-most-one is encoded pairwise, which propagates better than a
// sequential counter and keeps the search considerably faster at typical numbers of states.
constexpr int kPairwiseAtMostOneLimit = 32;

}  // namespace

DfaEncoding::DfaEncoding(const ObservationTree& tree, const std::vector<int>& basis, int number_of_states,
                         bool single_accepting_sink)
    : tree_(tree), basis_(basis), states_(number_of_states), used_(number_of_states, 0) {
    solver_.set("quiet", 1);
    // Stable mode only (target phases and reluctant restarts) favours satisfying assignments.
    solver_.set("stabilizeonly", 1);
    // Later clauses would mostly bring eliminated variables back.
    solver_.set("elim", 0);

    for (int node : basis_) basis_set_.insert(node);
    transitions_.resize(static_cast<std::size_t>(states_) * tree_.alphabet_size());
    for (auto& targets : transitions_) targets = new_variables(states_);
    outputs_ = new_variables(states_);
    for (const auto& targets : transitions_) add_exactly_one(targets);
    if (single_accepting_sink) {
        add_exactly_one(outputs_);
        for (int state = 0; state < states_; ++state)
            for (int a = 0; a < tree_.alphabet_size(); ++a)
                solver_.clause(-outputs_[state], transition(state, a)[state]);
    }
}

std::vector<int> DfaEncoding::new_variables(int count) {
    std::vector<int> variables(count);
    std::iota(variables.begin(), variables.end(), variable_count_ + 1);
    variable_count_ += count;
    return variables;
}

void DfaEncoding::add_exactly_one(const std::vector<int>& literals) {
    solver_.clause(literals);
    const int count = static_cast<int>(literals.size());
    if (count <= kPairwiseAtMostOneLimit) {
        for (int i = 0; i < count; ++i)
            for (int j = i + 1; j < count; ++j) solver_.clause(-literals[i], -literals[j]);
        return;
    }
    // Sinz's sequential counter: prefix[i] holds if one of literals[0..i] does.
    const std::vector<int> prefix = new_variables(count - 1);
    solver_.clause(-literals[0], prefix[0]);
    for (int i = 1; i < count - 1; ++i) {
        solver_.clause(-prefix[i - 1], prefix[i]);
        solver_.clause(-literals[i], -prefix[i - 1]);
        solver_.clause(-literals[i], prefix[i]);
    }
    solver_.clause(-literals[count - 1], -prefix[count - 2]);
}

bool DfaEncoding::is_allowed(int node, int state) const {
    // The basis nodes are pairwise apart, so this leaves each of them only its own state.
    if (state < static_cast<int>(basis_.size())) return !tree_.are_apart(node, basis_[state]);
    return !basis_set_.contains(node);
}

std::optional<Hypothesis> DfaEncoding::search(const Solve& solve, const std::optional<Hypothesis>& hint) {
    update();
    if (hint) suggest(*hint);
    const int result = solve(solver_);
    if (result == CaDiCaL::SATISFIABLE) return decode();
    if (result == CaDiCaL::UNSATISFIABLE) return std::nullopt;
    throw std::runtime_error("the SAT solver was interrupted");
}

void DfaEncoding::update() {
    mapping_.resize(tree_.size());
    excluded_.resize(tree_.size());

    for (int node : nodes_) exclude_states(node);

    // Earlier nodes restrict the search most, so start with those that are apart from many others.
    const auto& informative = tree_.informative_nodes();
    std::vector<int> new_nodes(informative.begin() + static_cast<std::ptrdiff_t>(nodes_.size()), informative.end());
    std::vector<int> degree(tree_.size());
    if (nodes_.empty())
        for (int node : new_nodes) degree[node] = tree_.apart_from(node).size();
    const auto rank = [&](int node) { return std::tuple(-degree[node], tree_.depth(node), node); };
    std::sort(new_nodes.begin(), new_nodes.end(), [&](int left, int right) { return rank(left) < rank(right); });
    for (int node : new_nodes) add_node(node);
    for (int node : new_nodes) add_edge_to(node);

    signatures_.resize(tree_.suffix_count(), Signature(states_));
    for (; encoded_known_ < tree_.known_nodes().size(); ++encoded_known_)
        add_output(tree_.known_nodes()[encoded_known_]);
    for (Signature& signature : signatures_) extend_signature(signature);
}

void DfaEncoding::exclude_states(int node) {
    for (int state = 0; state < states_; ++state)
        if (mapping_[node][state] && !excluded_[node][state] && !is_allowed(node, state)) {
            excluded_[node][state] = true;
            solver_.clause(-mapping_[node][state]);
        }
}

void DfaEncoding::add_node(int node) {
    auto& mapping = mapping_[node];
    mapping.assign(states_, 0);
    excluded_[node].assign(states_, false);
    std::vector<int> variables;
    for (int state = 0; state < states_; ++state)
        if (is_allowed(node, state)) variables.push_back(mapping[state] = new_variable());
    add_exactly_one(variables);

    const int position = static_cast<int>(nodes_.size());
    const int basis_size = static_cast<int>(basis_.size());
    nodes_.push_back(node);
    for (int state = basis_size + 1; state < states_; ++state) {
        if (!mapping[state]) continue;
        if (used_[state - 1]) solver_.clause(-mapping[state], used_[state - 1]);
        else solver_.clause(-mapping[state]);
    }
    for (int state = basis_size; state < states_; ++state) {
        const int literal = mapping[state], previous = used_[state];
        if (!literal) continue;
        if (!previous) {
            used_[state] = literal;
            continue;
        }
        const int current = used_[state] = new_variable();
        used_variables_.push_back({current, state, position});
        solver_.clause(-literal, current);
        solver_.clause(-previous, current);
        solver_.clause(-current, previous, literal);
    }
}

// map(u, s) & delta(s, a, t) -> map(ua, t); the transition is excluded if ua may not map to t.
void DfaEncoding::add_edge_to(int node) {
    if (tree_.parent(node) == kNone) return;
    const auto& source = mapping_[tree_.parent(node)];
    const auto& target = mapping_[node];
    for (int state = 0; state < states_; ++state) {
        if (!source[state]) continue;
        const auto& targets = transition(state, tree_.letter(node));
        for (int next = 0; next < states_; ++next) {
            if (target[next]) solver_.clause(-source[state], -targets[next], target[next]);
            else solver_.clause(-source[state], -targets[next]);
        }
    }
}

void DfaEncoding::add_output(int node) {
    const int sign = static_cast<int>(tree_.output(node));
    for (int state = 0; state < states_; ++state)
        if (mapping_[node][state]) solver_.clause(-mapping_[node][state], sign * outputs_[state]);

    int suffix = ObservationTree::kEmptySuffix;
    for (; tree_.parent(node) != kNone; node = tree_.parent(node)) {
        const int ancestor = tree_.parent(node);
        suffix = tree_.extended_suffix(tree_.letter(node), suffix);
        Signature& signature = signatures_[suffix];
        signature.occurrences.emplace_back(ancestor, sign);
        for (int state = 0; state < states_; ++state) {
            const int literal = mapping_[ancestor][state];
            if (!literal) continue;
            (sign > 0 ? signature.accepting : signature.rejecting)[state] = true;
            if (signature.variables[state]) solver_.clause(-literal, sign * signature.variables[state]);
        }
    }
}

void DfaEncoding::extend_signature(Signature& signature) {
    std::vector<int> new_states;
    for (int state = 0; state < states_; ++state)
        if (signature.accepting[state] && signature.rejecting[state] && !signature.variables[state]) {
            signature.variables[state] = new_variable();
            new_states.push_back(state);
        }
    if (new_states.empty()) return;
    for (auto [node, sign] : signature.occurrences)
        for (int state : new_states)
            if (mapping_[node][state]) solver_.clause(-mapping_[node][state], sign * signature.variables[state]);
}

void DfaEncoding::suggest(const Hypothesis& hint) {
    // The run of the hint on the tree. Informative nodes are listed after their parents.
    std::vector<int> run(tree_.size(), 0);
    for (int node : tree_.informative_nodes())
        if (tree_.parent(node) != kNone) run[node] = hint.transitions[run[tree_.parent(node)]][tree_.letter(node)];

    // Renumber the non-basis states of the hint by value precedence.
    std::vector<int> renumbering(hint.size(), kNone);
    int next_state = 0;
    const auto number = [&](int state) {
        if (renumbering[state] == kNone) renumbering[state] = next_state++;
    };
    for (std::size_t state = 0; state < basis_.size(); ++state) number(static_cast<int>(state));
    for (int node : nodes_) number(run[node]);
    for (int state = 0; state < hint.size(); ++state) number(state);
    Hypothesis dfa{std::vector<std::vector<int>>(hint.size()), std::vector<bool>(hint.size())};
    for (int state = 0; state < hint.size(); ++state) {
        dfa.accepting[renumbering[state]] = hint.accepting[state];
        for (int target : hint.transitions[state]) dfa.transitions[renumbering[state]].push_back(renumbering[target]);
    }

    // States beyond the hint, and transitions into them, are suggested to be unused.
    const auto phase = [this](int variable, bool value) { solver_.phase(value ? variable : -variable); };
    for (int state = 0; state < states_; ++state) {
        const bool hinted = state < hint.size();
        phase(outputs_[state], hinted && dfa.accepting[state]);
        for (int a = 0; a < tree_.alphabet_size(); ++a)
            for (int target = 0; target < states_; ++target)
                phase(transition(state, a)[target], hinted && dfa.transitions[state][a] == target);
    }
    std::vector<int> first_use(states_, static_cast<int>(nodes_.size()));
    for (std::size_t position = 0; position < nodes_.size(); ++position) {
        const int state = renumbering[run[nodes_[position]]];
        first_use[state] = std::min(first_use[state], static_cast<int>(position));
        for (int candidate = 0; candidate < states_; ++candidate)
            if (const int variable = mapping_[nodes_[position]][candidate]) phase(variable, candidate == state);
    }
    for (const auto& [variable, state, position] : used_variables_) phase(variable, first_use[state] <= position);

    // Outputs of the hinted states after every suffix.
    std::vector<bool> suffix_outputs(signatures_.size() * hint.size());
    std::copy(dfa.accepting.begin(), dfa.accepting.end(), suffix_outputs.begin());
    const auto index = [&](int suffix, int state) { return static_cast<std::size_t>(suffix) * hint.size() + state; };
    for (int suffix = 1; suffix < tree_.suffix_count(); ++suffix)
        for (int state = 0; state < hint.size(); ++state) {
            const int next = dfa.transitions[state][tree_.suffix_letter(suffix)];
            const bool output = suffix_outputs[index(tree_.suffix_rest(suffix), next)];
            suffix_outputs[index(suffix, state)] = output;
            if (const int variable = signatures_[suffix].variables[state]) phase(variable, output);
        }
}

Hypothesis DfaEncoding::decode() {
    Hypothesis hypothesis;
    for (int state = 0; state < states_; ++state) {
        hypothesis.accepting.push_back(solver_.val(outputs_[state]) > 0);
        auto& row = hypothesis.transitions.emplace_back();
        for (int a = 0; a < tree_.alphabet_size(); ++a) {
            const auto& targets = transition(state, a);
            const auto target =
                std::find_if(targets.begin(), targets.end(), [this](int variable) { return solver_.val(variable) > 0; });
            if (target == targets.end()) throw std::logic_error("the solver selected no target for a transition");
            row.push_back(static_cast<int>(target - targets.begin()));
        }
    }
    return hypothesis;
}

}  // namespace lsharp_square
