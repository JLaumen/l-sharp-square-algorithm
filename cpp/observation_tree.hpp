// Observation tree with three-valued outputs and incrementally maintained apartness.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace lsharp_square {

using Word = std::vector<int>;

// Growing set of small non-negative integers.
class IndexSet {
public:
    void insert(int index);
    bool contains(int index) const {
        const std::size_t block = static_cast<std::size_t>(index) / 64;
        return block < blocks_.size() && (blocks_[block] >> (index % 64) & 1);
    }
    bool includes(const IndexSet& other) const;
    int size() const;

private:
    std::vector<std::uint64_t> blocks_;
};

enum class Output : std::int8_t { Rejecting = -1, Unknown = 0, Accepting = 1 };

// The words observed so far. Node 0 is the root and children have larger numbers than parents.
//
// A node is *informative* if it or a descendant has a known output; the root always counts as
// informative. Two nodes are *apart* if some suffix leads to different known outputs from them.
// Known outputs never change, so informative nodes and apart pairs are only ever added.
//
// If unknown outputs are prefix-closed, every extension of an unknown word is unknown as well.
// Such extensions are not stored, unless a counterexample passes through them. The empty word is an
// exception: its extensions are always queried.
//
// If accepted words are extension-closed, every extension of an accepted word is accepted as well. Such
// extensions are not stored either, and an accepted word with a rejected extension is an error.
class ObservationTree {
public:
    static constexpr int kNone = -1;
    static constexpr int kEmptySuffix = 0;

    ObservationTree(int alphabet_size, bool prefix_closed, bool accepting_closed);

    int alphabet_size() const { return alphabet_size_; }
    int size() const { return static_cast<int>(nodes_.size()); }
    int parent(int node) const { return nodes_[node].parent; }
    int letter(int node) const { return nodes_[node].letter; }  // On the edge from the parent.
    int depth(int node) const { return nodes_[node].depth; }
    Output output(int node) const { return nodes_[node].output; }
    int child(int node, int letter) const {
        const int row = nodes_[node].child_row;
        return row == kNone ? kNone : children_[static_cast<std::size_t>(row) * alphabet_size_ + letter];
    }
    // Whether the outputs of all missing descendants of the node follow from the assumptions above.
    bool is_closed(int node) const { return nodes_[node].closed; }
    bool is_informative(int node) const { return nodes_[node].informative; }
    Word word(int node) const;

    // Nodes in the order in which they became informative (parents first) or known.
    const std::vector<int>& informative_nodes() const { return informative_nodes_; }
    const std::vector<int>& known_nodes() const { return known_nodes_; }

    int add_child(int node, int letter, Output output);
    // Give a node with an unknown output a known one.
    // Throws std::invalid_argument if accepted words are not extension-closed, contrary to the assumption.
    void set_known(int node, Output output);

    const IndexSet& apart_from(int node) const { return apart_[node]; }
    bool are_apart(int first, int second) const { return apart_[first].contains(second); }

    // Suffixes that lead from some node to a known output are numbered, with 0 for the empty one.
    // Suffix i > 0 is the letter `suffix_letter(i)` followed by the suffix `suffix_rest(i)` < i.
    int suffix_count() const { return static_cast<int>(suffixes_.size()); }
    int suffix_letter(int suffix) const { return suffixes_[suffix].letter; }
    int suffix_rest(int suffix) const { return suffixes_[suffix].rest; }
    // The suffix `letter + rest`, which must lead from some node to a known output.
    int extended_suffix(int letter, int rest) const { return suffix_extensions_.at(extension_key(letter, rest)); }

    // Compare the incremental apartness relation with its definition; throws if they differ.
    void check_apartness() const;

private:
    struct Node {
        int parent, letter, depth;
        int child_row = kNone;  // In `children_`; most nodes are leaves and have none.
        Output output = Output::Unknown;
        bool closed = false, informative = false;
    };
    struct Suffix {
        int letter, rest;
        std::vector<int> rejecting = {}, accepting = {};  // Nodes with that output after the suffix.
    };

    int new_node(int parent, int letter, int depth);
    std::uint64_t extension_key(int letter, int rest) const {
        return static_cast<std::uint64_t>(rest) * alphabet_size_ + letter;
    }
    void mark_informative(int node);
    void check_accepting_closed(int node, Output output) const;
    // Whether the node or a stored descendant has the given output.
    bool leads_to(int node, Output target) const;
    bool compare_subtrees(int first, int second) const;

    int alphabet_size_;
    bool prefix_closed_, accepting_closed_;
    std::vector<Node> nodes_;
    std::vector<int> children_;
    std::vector<int> informative_nodes_, known_nodes_;
    std::vector<IndexSet> apart_;
    std::vector<Suffix> suffixes_;
    // Sparse, as there can be many suffixes and few of them have more than one extension.
    std::unordered_map<std::uint64_t, int> suffix_extensions_;
};

}  // namespace lsharp_square
