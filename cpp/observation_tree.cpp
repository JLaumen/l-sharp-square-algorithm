#include "observation_tree.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace lsharp_square {

void IndexSet::insert(int index) {
    const std::size_t block = static_cast<std::size_t>(index) / 64;
    if (block >= blocks_.size()) blocks_.resize(block + 1);
    blocks_[block] |= std::uint64_t{1} << (index % 64);
}

bool IndexSet::includes(const IndexSet& other) const {
    for (std::size_t block = 0; block < other.blocks_.size(); ++block) {
        const std::uint64_t own = block < blocks_.size() ? blocks_[block] : 0;
        if (other.blocks_[block] & ~own) return false;
    }
    return true;
}

int IndexSet::size() const {
    int count = 0;
    for (std::uint64_t block : blocks_) count += std::popcount(block);
    return count;
}

ObservationTree::ObservationTree(int alphabet_size, bool prefix_closed, bool accepting_closed)
    : alphabet_size_(alphabet_size), prefix_closed_(prefix_closed), accepting_closed_(accepting_closed) {
    mark_informative(new_node(kNone, kNone, 0));
    suffixes_.push_back({kNone, kNone});  // The empty suffix.
}

int ObservationTree::new_node(int parent, int letter, int depth) {
    nodes_.push_back(Node{parent, letter, depth});
    apart_.emplace_back();
    return size() - 1;
}

Word ObservationTree::word(int node) const {
    Word word(depth(node));
    for (; parent(node) != kNone; node = parent(node)) word[depth(node) - 1] = letter(node);
    return word;
}

int ObservationTree::add_child(int node, int letter, Output output) {
    const int child = new_node(node, letter, depth(node) + 1);
    int& row = nodes_[node].child_row;
    if (row == kNone) {
        row = static_cast<int>(children_.size() / alphabet_size_);
        children_.resize(children_.size() + alphabet_size_, kNone);
    }
    children_[static_cast<std::size_t>(row) * alphabet_size_ + letter] = child;
    nodes_[child].closed = nodes_[node].closed || (prefix_closed_ && output == Output::Unknown);
    if (output != Output::Unknown) set_known(child, output);
    return child;
}

void ObservationTree::mark_informative(int node) {
    std::vector<int> path;
    for (; node != kNone && !is_informative(node); node = parent(node)) path.push_back(node);
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        nodes_[*it].informative = true;
        informative_nodes_.push_back(*it);
    }
}

bool ObservationTree::leads_to(int node, Output target) const {
    if (output(node) == target) return true;
    for (int a = 0; a < alphabet_size_; ++a)
        if (child(node, a) != kNone && leads_to(child(node, a), target)) return true;
    return false;
}

void ObservationTree::check_accepting_closed(int node, Output output) const {
    bool violated = false;
    if (output == Output::Accepting) violated = leads_to(node, Output::Rejecting);
    else
        for (int ancestor = parent(node); ancestor != kNone; ancestor = parent(ancestor))
            violated |= nodes_[ancestor].output == Output::Accepting;
    if (violated) throw std::invalid_argument("a rejected word extends an accepted word");
}

void ObservationTree::set_known(int node, Output output) {
    if (nodes_[node].output != Output::Unknown) throw std::logic_error("the output of the word is already known");
    if (accepting_closed_) check_accepting_closed(node, output);
    nodes_[node].output = output;
    if (accepting_closed_ && output == Output::Accepting) nodes_[node].closed = true;
    known_nodes_.push_back(node);
    mark_informative(node);

    // Every ancestor is now apart from the nodes with the opposite output after the same suffix.
    int suffix = kEmptySuffix;
    for (int ancestor = node;; ancestor = parent(ancestor)) {
        auto& [last_letter, rest, rejecting, accepting] = suffixes_[suffix];
        const bool accepts = output == Output::Accepting;
        for (int other : accepts ? rejecting : accepting) {
            apart_[ancestor].insert(other);
            apart_[other].insert(ancestor);
        }
        (accepts ? accepting : rejecting).push_back(ancestor);

        if (parent(ancestor) == kNone) break;
        const auto [extension, is_new] =
            suffix_extensions_.try_emplace(extension_key(letter(ancestor), suffix), suffix_count());
        if (is_new) suffixes_.push_back({letter(ancestor), suffix});
        suffix = extension->second;
    }
}

bool ObservationTree::compare_subtrees(int first, int second) const {
    if (output(first) != Output::Unknown && output(second) != Output::Unknown && output(first) != output(second))
        return true;
    for (int a = 0; a < alphabet_size_; ++a)
        if (child(first, a) != kNone && child(second, a) != kNone && compare_subtrees(child(first, a), child(second, a)))
            return true;
    return false;
}

void ObservationTree::check_apartness() const {
    for (int first = 0; first < size(); ++first)
        for (int second = 0; second < size(); ++second)
            if (are_apart(first, second) != compare_subtrees(first, second))
                throw std::logic_error("the apartness relation is inconsistent with the observation tree");
}

}  // namespace lsharp_square
