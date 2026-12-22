// Python bindings: the module lsharp_square._core.
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <chrono>
#include <exception>
#include <memory>
#include <optional>

#include "learner.hpp"

namespace nb = nanobind;
using namespace lsharp_square;

namespace {

// Stops the solver once a Python signal handler raises, e.g. KeyboardInterrupt.
class SignalTerminator : public CaDiCaL::Terminator {
public:
    bool terminate() override {
        const auto now = Clock::now();
        if (error_ || now < next_check_) return error_ != nullptr;
        next_check_ = now + std::chrono::milliseconds(50);
        nb::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) error_ = std::make_exception_ptr(nb::python_error());
        return error_ != nullptr;
    }

    void rethrow() const {
        if (error_) std::rethrow_exception(error_);
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point next_check_ = Clock::now() + std::chrono::milliseconds(50);
    std::exception_ptr error_;
};

int solve(CaDiCaL::Solver& solver) {
    SignalTerminator terminator;
    int result;
    {
        nb::gil_scoped_release release;
        solver.connect_terminator(&terminator);
        result = solver.solve();
        solver.disconnect_terminator();
    }
    terminator.rethrow();
    return result;
}

Output to_output(const nb::object& value) {
    if (value.is_none()) return Output::Unknown;
    return nb::bool_(value) ? Output::Accepting : Output::Rejecting;
}

}  // namespace

NB_MODULE(_core, module) {
    nb::class_<Hypothesis>(module, "Hypothesis")
        .def_ro("transitions", &Hypothesis::transitions)
        .def_ro("accepting", &Hypothesis::accepting);

    nb::class_<Learner>(module, "Learner")
        .def(
            "__init__",
            [](Learner* self, int alphabet_size, nb::callable membership, bool assume_prefix_closed,
               bool single_accepting_sink) {
                if (alphabet_size < 0) throw nb::value_error("alphabet_size must not be negative");
                auto query = [membership](const Word& word) { return to_output(membership(word)); };
                new (self) Learner(alphabet_size, query, solve, assume_prefix_closed, single_accepting_sink);
            },
            nb::arg("alphabet_size"), nb::arg("membership"), nb::arg("assume_prefix_closed") = true,
            nb::arg("single_accepting_sink") = false)
        .def("build_hypothesis", &Learner::build_hypothesis)
        .def("add_counterexample", &Learner::add_counterexample, nb::arg("word"))
        .def_prop_ro("rounds", [](const Learner& self) { return self.statistics().rounds; })
        .def_prop_ro("membership_queries", [](const Learner& self) { return self.statistics().membership_queries; })
        .def_prop_ro("membership_symbols", [](const Learner& self) { return self.statistics().membership_symbols; })
        .def_prop_ro("solver_seconds", [](const Learner& self) { return self.statistics().solver_seconds; })
        .def_prop_ro("nodes", [](const Learner& self) { return self.tree().size(); })
        .def_prop_ro("informative_nodes",
                     [](const Learner& self) { return self.tree().informative_nodes().size(); });
}
