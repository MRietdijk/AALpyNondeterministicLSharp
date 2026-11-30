# Equivalence oracle that computes shortest counterexamples via suspension-trace equivalence against the true LTS.
from collections import deque

from aalpy.automata import Lts, In
from aalpy.automata.Lts import Trace
from aalpy.base import Oracle, SUL

class PerfectKnowledgeLtsOracle(Oracle):

    def __init__(self, input_alphabet: list[In], sul: SUL, model_under_learning: Lts) -> None:
        super().__init__(input_alphabet, sul)
        self.model_under_learning = model_under_learning
        self.num_equiv_queries = 0

    def find_cex(self, hypothesis: Lts) -> Trace | None:
        """
        Checks suspension-trace equivalence between the hypothesis (a suspension automaton) and the model under learning
        with a breadth-first search over pairs of state sets, so the returned counterexample is a shortest one.

        :return Trace | None: A trace ending in a label that one system enables after the prefix and the other does not,
            None if the hypothesis and model have the same suspension traces.
        """
        model = self.model_under_learning
        self.num_queries += 1
        self.num_equiv_queries += 1

        start = (frozenset(hypothesis.state_after(hypothesis.initial_state, [])),
                 frozenset(model.state_after(model.initial_state, [])))
        visited = {start}
        queue: deque[tuple[frozenset, frozenset, Trace]] = deque([(start[0], start[1], [])])

        while queue:
            hyp_states, model_states, trace = queue.popleft()
            self.num_steps += 1

            hyp_outputs = hypothesis.out(set(hyp_states))
            model_outputs = model.out(set(model_states))
            if hyp_outputs != model_outputs:
                return trace + [(hyp_outputs ^ model_outputs).pop()]

            hyp_inputs = set(hypothesis.get_input_alphabet())
            model_inputs = set(model.get_input_alphabet())
            if hyp_inputs != model_inputs:
                return trace + [(hyp_inputs ^ model_inputs).pop()]

            for label in hyp_inputs | hyp_outputs:
                successors = (frozenset(hypothesis.after_states(set(hyp_states), [label])),
                              frozenset(model.after_states(set(model_states), [label])))
                if successors not in visited:
                    visited.add(successors)
                    queue.append((successors[0], successors[1], trace + [label]))

        return None
        
