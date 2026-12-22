"""The RERS system restricted to a test language."""

from aalpy.base import SUL


class SystemDCSULST(SUL):
    """Three-valued teacher: words that leave the language of the automaton ``T`` are unknown.

    ``system_sul`` returns for each step whether the bug was reached, or ``None`` if the input was
    illegal. Outputs are ``True``, ``False`` or, if unknown, ``None``.
    """

    def __init__(self, T, system_sul):
        super().__init__()
        self.T = T
        self.system_sul = system_sul

    def query(self, word):
        """Return the output of the complete word, instead of one output per symbol."""
        self.pre()
        output = False
        for letter in word:
            output = self.step(letter)
            if output is None:
                break
        self.post()
        self.num_queries += 1
        self.num_steps += len(word)
        return output

    def pre(self):
        self.system_sul.pre()
        self.T.reset_to_initial()

    def post(self):
        self.system_sul.post()
        self.T.reset_to_initial()

    def step(self, letter):
        in_language = self.T.step(letter)
        output = self.system_sul.step(letter)
        return output if in_language else None
