#include "learner.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace lsharp_square {

namespace {

constexpr int kNone = ObservationTree::kNone;

// All words up to the largest length with fewer than this many words are queried after each basis node.
constexpr int kExpansionWords = 1000;

int expansion_depth(int alphabet_size) {
    if (alphabet_size < 2) return alphabet_size;
    int depth = 0;
    for (long long words = alphabet_size; words < kExpansionWords; words *= alphabet_size) ++depth;
    return depth;
}

}  // namespace

Learner::Learner(int alphabet_size, Membership membership, Solve solve, bool assume_prefix_closed,
                 bool single_accepting_sink)
    : tree_(alphabet_size, assume_prefix_closed, single_accepting_sink),
      membership_(std::move(membership)),
      solve_(std::move(solve)),
      single_accepting_sink_(single_accepting_sink),
      expansion_depth_(expansion_depth(alphabet_size)) {
    if (const Output output = query({}); output != Output::Unknown) tree_.set_known(0, output);
}

Output Learner::query(const Word& word) {
    ++statistics_.membership_queries;
    statistics_.membership_symbols += static_cast<long long>(word.size());
    return membership_(word);
}

// The child of `node` that `word` leads to. It is queried if it is not stored yet, unless its output
// follows from that of `node`; then there is none.
int Learner::observe_child(int node, const Word& word) {
    const int child = tree_.child(node, word.back());
    if (child != kNone || tree_.is_closed(node)) return child;
    return tree_.add_child(node, word.back(), query(word));
}

Hypothesis Learner::build_hypothesis() {
    do {
        extend_basis();
    } while (identify_frontiers());
#ifdef LSHARP_SQUARE_CHECKS
    tree_.check_apartness();
#endif
    while (true) {
        ++statistics_.rounds;
        if (auto hypothesis = find_hypothesis()) return *hypothesis;
    }
}

void Learner::add_counterexample(const Word& word) {
    const auto query_known = [&] {
        const Output output = query(word);
        if (output == Output::Unknown) throw std::invalid_argument("the output of the counterexample is unknown");
        return output;
    };
    int node = 0;
    Word prefix;
    for (int letter : word) {
        if (letter < 0 || letter >= tree_.alphabet_size()) throw std::invalid_argument("unknown input symbol");
        prefix.push_back(letter);
        if (prefix.size() == word.size() && tree_.child(node, letter) == kNone) {
            tree_.add_child(node, letter, query_known());
            return;
        }
        const int next = observe_child(node, prefix);
        node = next != kNone ? next : tree_.add_child(node, letter, Output::Unknown);
    }
    if (tree_.output(node) != Output::Unknown)
        throw std::invalid_argument("the hypothesis already agrees with the output of the counterexample");
    tree_.set_known(node, query_known());
}

// Add nodes that are apart from the whole basis to it, and query the words around each of them.
void Learner::extend_basis() {
    for (int node; (node = find_next_basis_node()) != kNone;) {
        basis_.push_back(node);
        basis_set_.insert(node);
        state_bound_ = std::max(state_bound_, static_cast<int>(basis_.size()));
        encoding_.reset();
        last_hypothesis_.reset();
        Word word = tree_.word(node);
        expand(node, word, expansion_depth_);
    }
}

// The first of the shallowest nodes that are apart from the whole basis.
int Learner::find_next_basis_node() const {
    int best = kNone;
    for (int node : tree_.informative_nodes())
        if ((best == kNone || std::pair(tree_.depth(node), node) < std::pair(tree_.depth(best), best)) &&
            !basis_set_.contains(node) && tree_.apart_from(node).includes(basis_set_))
            best = node;
    return best;
}

// Query all words that extend `word`, the word of `node`, by up to `depth` letters.
void Learner::expand(int node, Word& word, int depth) {
    if (depth == 0) return;
    for (int letter = 0; letter < tree_.alphabet_size(); ++letter) {
        word.push_back(letter);
        if (const int next = observe_child(node, word); next != kNone) expand(next, word, depth - 1);
        word.pop_back();
    }
}

// Try to leave each successor of a basis node with one compatible basis node. Returns whether
// anything new was learned.
bool Learner::identify_frontiers() {
    bool extended = false;
    for (int basis_node : basis_)
        for (int letter = 0; letter < tree_.alphabet_size(); ++letter) {
            const int node = tree_.child(basis_node, letter);
            if (node == kNone || basis_set_.contains(node) || tree_.is_closed(node)) continue;
            while (identify(node)) extended = true;
        }
    return extended;
}

// Query suffixes that distinguish two basis nodes compatible with `frontier_node`, shortest first,
// until one leads to a known output.
bool Learner::identify(int frontier_node) {
    struct Group {
        Word suffix;
        std::vector<int> nodes;  // The nodes reached by the suffix from the compatible basis nodes.
    };
    std::vector<Group> groups(1);
    for (int basis_node : basis_)
        if (!tree_.are_apart(frontier_node, basis_node)) groups[0].nodes.push_back(basis_node);
    if (groups[0].nodes.size() < 2) return false;

    for (std::size_t index = 0; index < groups.size(); ++index) {
        const Group group = std::move(groups[index]);
        const auto has_output = [&](Output output) {
            return std::any_of(group.nodes.begin(), group.nodes.end(),
                               [&](int node) { return tree_.output(node) == output; });
        };
        if (has_output(Output::Accepting) && has_output(Output::Rejecting) &&
            observe_suffix(frontier_node, group.suffix))
            return true;
        for (int letter = 0; letter < tree_.alphabet_size(); ++letter) {
            std::vector<int> nodes;
            for (int node : group.nodes)
                if (const int child = tree_.child(node, letter); child != kNone && tree_.is_informative(child))
                    nodes.push_back(child);
            if (nodes.size() < 2) continue;
            groups.push_back({group.suffix, std::move(nodes)});
            groups.back().suffix.push_back(letter);
        }
    }
    return false;
}

// Query the missing prefixes of a suffix after `node`. Returns whether a new output is known.
bool Learner::observe_suffix(int node, const Word& suffix) {
    const std::size_t known = tree_.known_nodes().size();
    Word word = tree_.word(node);
    for (int letter : suffix) {
        word.push_back(letter);
        node = observe_child(node, word);
        if (node == kNone) break;
    }
    return tree_.known_nodes().size() > known;
}

// Search a DFA with `state_bound_` states that is consistent with the observations. If there is none,
// raise the bound.
std::optional<Hypothesis> Learner::find_hypothesis() {
    const auto start = std::chrono::steady_clock::now();
    if (!encoding_) encoding_.emplace(tree_, basis_, state_bound_, single_accepting_sink_);
    // The next hypothesis mostly differs from the last one only where new observations contradict it.
    auto hypothesis = encoding_->search(solve_, last_hypothesis_);
    if (hypothesis) {
        last_hypothesis_ = hypothesis;
    } else {
        ++state_bound_;
        encoding_.reset();
    }
    statistics_.solver_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return hypothesis;
}

}  // namespace lsharp_square
