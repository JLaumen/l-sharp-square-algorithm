"""The system class of the paper on automata models for bug description, run by one Java process.

``RERSSULST`` of the paper's repository starts one or two Java processes per step. ``FastRERSSULST`` replaces only that
part, so the outputs and the counted steps and restarts stay the same.
"""

import subprocess

from rers_sul_s_t import RERSSULST
from system import PROGRAMS, SYSTEMS

ILLEGAL = "Illegal"


class FastRERSSULST(RERSSULST):
    """Drop-in replacement for ``RERSSULST``.

    A state is a pair of the number of asserts since the bug, or ``-`` before the bug, and the number of the state in
    the Java process. The first part is only used in the setups with asserts.
    """

    def __init__(self, benchmark, t_type, **options):
        super().__init__(benchmark, t_type, **options)
        self.with_asserts = t_type in ("3", "5")
        # The systems accept every input after the bug, even "assert".
        self.inputs = list(dict.fromkeys(self.alphabet))
        self.successors = {}  # Per state number, the target and whether the bug is reached, for each legal input.
        [directory] = SYSTEMS.glob(f"*/{benchmark}")
        self.process = subprocess.Popen(
            ["java", "-cp", f"{directory}:{PROGRAMS}", "BugExplorer", f"{benchmark}_Reach", ",".join(self.inputs)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.init_state, self.init_hash = ("-", 0), 0  # This keeps compute_init from starting a process.

    def close(self):
        self.process.kill()
        self.process.communicate()

    def compute_transition(self, s, a):
        self.system_steps += 1
        self.steps_since_last_init += 1
        if (s, a) not in self.memory:
            self.memory[s, a] = result = self.run_step(s, a)
            output, _, new_hash, legality = result
            self.in_system_memory.setdefault(new_hash, (legality, output))
        result = self.memory[s, a]
        if result[-1] == "Legal":
            self.system_steps_knowing_s += 1
            self.steps_since_last_init_knowing_s += 1
        return result

    def run_step(self, state, letter):
        """Return the output, the new state, its hash and the legality, like the main methods of the Java programs."""
        asserts, number = state
        if self.with_asserts and asserts != "-" and letter == "assert":
            asserts = str(min(int(asserts) + 1, 3))
        if number not in self.successors:
            self.successors[number] = self.request(number)
        if letter not in self.successors[number]:
            return ILLEGAL, (asserts, number), number, ILLEGAL
        target, bug = self.successors[number][letter]
        output = "error" if bug else ""
        if self.with_asserts and bug and asserts != "3":  # As in DelayWrapper.java.
            output = "_none_"
            asserts = "0" if asserts == "-" else asserts
        return output, (asserts, target), target, "Legal"

    def request(self, number):
        self.process.stdin.write(f"{number}\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("The Java process of the RERS system stopped")
        pairs = (entry.split(":") for entry in line.split())
        return {self.inputs[int(letter)]: (int(target.rstrip("!")), target.endswith("!")) for letter, target in pairs}
