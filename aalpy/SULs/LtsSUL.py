# SUL wrapping an in-memory LTS, answering output queries with the outputs enabled after a trace.
from random import choice

from aalpy.automata import Lts, Out, In
from aalpy.automata.Lts import Label, Trace
from aalpy.base import SUL

class LtsRandomSUL(SUL):
    """
    System under learning that wraps an in-memory LTS. It keeps track of where we are in the model by steps.
    It can step to new states via inputs, and query the sul for an output in the current state.
    """

    def __init__(self, lts: Lts) -> None:
        """
        Creates a SUL wrapping an LTS.

        :param Lts lts: The LTS to wrap.
        """
        super().__init__()
        self.lts: Lts = lts
        self.lts.reset_to_initial()

    def pre(self) -> None:
        """
        Resets the current state to the initial state.
        """
        self.lts.reset_to_initial()

    def post(self) -> None:
        """
        Performs no cleanup.
        """
        pass

    def step(self, input_label: In) -> None:
        """
        Takes the input transition in the current state.

        :param In input_label: The input to apply.
        """
        self.num_steps += 1
        self.lts.step(input_label)

    def query(self) -> Out:
        """
        Lets the system produce one output (or quiescence) in the current state and moves along it.

        :return Out: The produced output.
        """
        self.num_queries += 1
        return self.lts.step(None)


class LtsCompleteSUL(SUL):
    """
    System under learning that wraps an in-memory LTS. It keeps track of the set of states the LTS can be in
    (Lts.current_states) and answers output queries with the outputs enabled in those states.
    """

    def __init__(self, lts: Lts) -> None:
        """
        Creates a SUL wrapping an LTS.

        :param Lts lts: The LTS to wrap.
        """
        super().__init__()
        self.lts: Lts = lts
        self.current_states = self.lts.state_after(self.lts.initial_state, ())

    def pre(self) -> None:
        """
        Resets the current states of the wrapped LTS to its initial state.
        """
        self.lts.reset_to_initial()
        self.current_states = self.lts.state_after(self.lts.initial_state, ())

    def post(self) -> None:
        """
        Performs no cleanup, as the wrapped LTS requires none between queries.
        """
        pass

    def step(self, letter: Label) -> None:
        """
        Moves the current states of the wrapped LTS to the states after a single label.

        :param Label letter: Input or output label that is executed on the wrapped LTS.
        :raises ValueError: If the label is not enabled in the current states.
        """
        self.num_steps += 1
        states = self.lts.after_states(self.current_states, (letter,))
        if not states:
            raise ValueError(f"{letter} is not enabled after the executed trace")
        self.current_states = states

    def query(self, trace: Trace, outputs: set[Out]) -> Out | None:
        """
        Performs an output query on the SUL. Before the query, pre() method is called and after the query post()
        method is called. Each label in the trace is executed using the step method.

        :param Trace trace: Trace executed from the initial state.
        :param set[Out] outputs: Outputs already observed after the trace.
        :return Out | None: An output enabled after the trace that is not in outputs, None if outputs contains all
            outputs enabled after the trace.
        :raises ValueError: If the trace is not a trace of the LTS, or outputs contains an output that is not
            enabled after the trace.
        """
        self.pre()
        self.num_queries += 1

        for label in trace:
            self.step(label)

        enabled_outputs = self.lts.out(self.current_states)
        self.post()

        if outputs - enabled_outputs:
            raise ValueError(f"{outputs - enabled_outputs} is/are not enabled after {trace}")
        if enabled_outputs == outputs:
            return None

        return choice(list(enabled_outputs - outputs))
