# A learning algorithm which discovers an LTS by randomly choosing between the actions 'try output', 'try input' and 'stop discovering'.
from enum import Enum
from random import choice, sample
from time import perf_counter
from pathlib import Path
import numpy as np
from time import sleep


from aalpy.utils import load_automaton_from_file
from aalpy.automata import Lts, SuspensionAutomaton, In
from aalpy.oracles import PerfectKnowledgeLtsOracle
from aalpy.SULs import LtsRandomSUL
from aalpy.learning_algs.non_deterministic.LtsObservationTree import LtsObservationTree, LtsNode
from aalpy.utils import save_automaton_to_file
from aalpy.utils.BenchmarkLtsModels import volpato_tretmans_2_iots
from aalpy.automata.Lts import Trace, Out, In

DECISION_INPUT_NAME             = "input_decisions"
DECISION_OUTPUT_NAME            = "output_decisions"
DECISION_RESET_NAME             = "reset_decisions"
NR_OF_TREE_STATES_NAME          = "nr_of_tree_states"
NR_OF_HYPOTHESIS_STATES_NAME    = "nr_of_hypothesis_states"
RUN_TIME_NAME                   = "runtime_(s)"
BASIS_RESET_NAME                = "basis_reset"
MODEL_IS_LEARNED_NAME           = "model_is_learned"
REQUIRED_OUTPUTS_NAME           = "required_nr_of_output_queries"
REQUIRED_INPUTS_NAME            = "required_nr_of_inputs"
REQUIRED_RESETS_NAME            = "required_nr_of_resets"
REQUIRED_NR_OF_TREE_STATES      = "required_nr_of_tree_states"
REQUIRED_RUNTIME                = "required_runtime"



class Decision(Enum):
    DO_OUTPUT = 1
    DO_INPUT = 2
    RESET = 3
    DO_PROMOTION = 4

class RandomLtsDiscovery():
    """
    The wrapper class for the Random LTS Discovery algorithm
    """

    def __init__(self, alphabet: list[In], sul: LtsRandomSUL, model_under_learning: Lts) -> None:
        """
        The constructor of RandomLtsDiscovery

        :param set[In] alphabet: The input alphabet.
        :param LtsCompleteSUL sul: System under learning.
        :param Lts model_under_learning: The actual labelled transition system.
        """
        self.sul: LtsRandomSUL = sul
        self.oracle = PerfectKnowledgeLtsOracle(alphabet, sul, model_under_learning)
        self.observation_tree = LtsObservationTree(set(alphabet), sul, self.oracle)
        self.alphabet = alphabet
        self.stop_requested = False

        self.statistics = {
            DECISION_INPUT_NAME: .0,
            DECISION_OUTPUT_NAME: .0,
            DECISION_RESET_NAME: .0,
            NR_OF_TREE_STATES_NAME: .0,
            NR_OF_HYPOTHESIS_STATES_NAME: .0,
            RUN_TIME_NAME: .0,
            BASIS_RESET_NAME: .0,
            MODEL_IS_LEARNED_NAME: .0,
            REQUIRED_OUTPUTS_NAME: .0,
            REQUIRED_INPUTS_NAME: .0,
            REQUIRED_RESETS_NAME: .0,
            REQUIRED_NR_OF_TREE_STATES: .0,
            REQUIRED_RUNTIME: .0,
        }

    def get_statistics(self) -> dict[str, float]:
        return self.statistics

    def do_output(self, current_node: LtsNode) -> tuple[LtsNode, Out]:
        self.statistics[DECISION_OUTPUT_NAME] += 1
        output = self.sul.query()
        current_node.add_node_out_step()

        # Checks if the current node is already complete, while another output is found.
        # If this is the case, the basis is not valid anymore, and we do a reset of the basis.
        if current_node.is_complete and (output not in current_node.outputs()):
            self.statistics[BASIS_RESET_NAME] += 1
            self.observation_tree.reset_basis()


        return current_node.extend_and_get(output), output

    def do_input(self, current_node: LtsNode, input_label: In) -> LtsNode:
        self.statistics[DECISION_INPUT_NAME] += 1
        self.sul.step(input_label)
        return current_node.extend_and_get(input_label)

    def do_reset(self):
        self.statistics[DECISION_RESET_NAME] += 1
        self.sul.pre()

    def do_action(self, current_node: LtsNode, decision: Decision) -> tuple[LtsNode, str]:
        """
        Gets an action:
        - DO_INPUT: Does one input from the current state
        - DO_OUTPUT: Requests one output from the current state
        - RESET: Resets the sul to the initial state.

        Adds the result to the tree, and returns the next node.

        :param LtsNode current_node: The current to do the action from.
        :param Decision decision: The decision made.
        :return tuple[LtsNode, str]: The next node for the next decision, and a short description of the action taken.
        """
        
        
        match decision:
            case Decision.DO_INPUT:
                chosen_input = choice(self.alphabet)
                next_node = self.do_input(current_node, chosen_input)
                return next_node, f"INPUT {chosen_input}"
            case Decision.DO_OUTPUT:
                next_node, output = self.do_output(current_node)
                return next_node, f"OUTPUT {output}"
            case Decision.RESET:
                self.do_reset()
                return self.observation_tree.root, "RESET"
            case Decision.DO_PROMOTION:
                self.observation_tree.promotion_rule()
                return current_node, "PROMOTION"
            case _:
                raise ValueError("Decision not implemented.")      

    def _current_hypothesis(self) -> SuspensionAutomaton:
        """
        Builds the (possibly partial) hypothesis of the current tree. 

        :return SuspensionAutomaton: The hypothesis, without the input transitions that are not yet enabled in the basis.
        """
        return self.observation_tree.build_hypothesis(random_frontier_merges=True, allow_partial=True)

    def _draw(self, view, step: int, action: str, current_node: LtsNode, depth_below_frontier: int) -> SuspensionAutomaton:
        """
        Draws the current tree and hypothesis in the live view.

        :param LiveDiscoveryView view: The view to draw in.
        :param int step: The number of actions done so far.
        :param str action: The description of the last action.
        :param LtsNode current_node: The node the algorithm is currently at, which gets highlighted.
        :param int depth_below_frontier: The number of tree levels drawn below the deepest frontier node.
        :return SuspensionAutomaton: The hypothesis that was drawn.
        """
        hypothesis = self._current_hypothesis()
        tree = self.observation_tree

        max_depth = tree.get_frontier_depth() + depth_below_frontier
        while max_depth > 0 and tree.get_nr_of_states(max_depth) > view.max_tree_nodes:
            max_depth -= 1

        status = (f"step {step}  |  last action: {action}  |  tree: {tree.get_nr_of_states()} nodes "
                  f"(drawn to depth {max_depth})  |  basis: {len(tree.basis)}  |  hypothesis: {len(hypothesis.states)} states")
        view.draw(tree.to_dot(highlight={current_node}, max_depth=max_depth),
                  save_automaton_to_file(hypothesis, file_type='string'),
                  status)
        return hypothesis

    def request_stop(self):
        self.stop_requested = True

    def model_is_learned(self):
        try:
            hypothesis = self.observation_tree.build_hypothesis()
        except AssertionError:
            return False
        return self.oracle.find_cex(hypothesis) is None

    def mean_depth_of_frontier(self) -> int:
        frontier = self.observation_tree.get_frontier()

        if not frontier:
            return 1
        
        depths = []

        for node in frontier:
            depths.append(node.nr_of_predecessors())

        return int(np.max(depths))

    def softmax_decisions(self, x: dict[Decision, float]) -> dict[Decision, float]:
        keys = list(x.keys())
        values = np.array(list(x.values()), dtype=float)
        e = np.exp(values - values.max())
        probs = e / e.sum()
        return dict(zip(keys, probs.tolist()))

    def suggest_trace(self, current_node: LtsNode) -> Trace | None:
        if not self.observation_tree.is_in_frontier(current_node):
            return None
        
        candidate_set = self.observation_tree.find_candidates(current_node)

        if len(candidate_set) < 2:
            return None

        candidates = sample(list(candidate_set), 2)

        witness = choice(list(candidates[0].witness_list[candidates[1]]))

        return witness

    def do(self, begin_node: LtsNode, trace: Trace) -> tuple[LtsNode, bool]:
        current_node = begin_node
        current_trace = trace
        while current_trace:
            current_label = current_trace[0]
            current_trace = current_trace[1:]

            if isinstance(current_label, Out):
                current_node, output = self.do_output(current_node)
                if output != current_label:
                    return current_node, False
            elif isinstance(current_label, In):
                current_node = self.do_input(current_node, current_label)

        return current_node, True
        
        
    def calculate_stochastic_current_policy_action(self, current_node: LtsNode) -> Decision:
        """
        Calculates the local best policy action to do with current information

        :return list[Decision]: Current best actions to take.
        """
        DEPTH_AFTER_FRONTIER = 1
        
        
        decisions = {
            Decision.DO_INPUT: 1.,
            Decision.DO_OUTPUT: 1.,
            Decision.DO_PROMOTION: 1.,
            Decision.RESET: 1.,
        }


        weight_resetting = current_node.nr_of_predecessors() / (self.mean_depth_of_frontier() + DEPTH_AFTER_FRONTIER)

        decisions[Decision.RESET] = weight_resetting

        decisions = self.softmax_decisions(decisions)
        
        return np.random.choice(list(decisions.keys()), p=list(decisions.values()))

    def print_statistics(self) -> None:
        """Pretty-print the statistics dict as an aligned table."""

        def fmt(name, value):
            if name == RUN_TIME_NAME:
                return f"{value:,.3f} s"
            # Counts are stored as floats; show them as ints when they're whole numbers
            if float(value).is_integer():
                return f"{int(value):,}"
            return f"{value:,.2f}"

        rows = [(str(k), fmt(k, v)) for k, v in self.statistics.items()]
        key_w = max(len(k) for k, _ in rows)
        val_w = max(len(v) for _, v in rows)
        width = key_w + val_w + 3

        print(f"┌{'─' * (width + 2)}┐")
        print(f"│ {"Random Lts Discovery".center(width)} │")
        print(f"├{'─' * (width + 2)}┤")
        for k, v in rows:
            print(f"│ {k.ljust(key_w)} : {v.rjust(val_w)} │")
        print(f"└{'─' * (width + 2)}┘")


    def run(self, state_visits_before_completion: int, visualize: bool = False, redraw_interval: float = 0.5,
            max_steps: int | None = None, depth_below_frontier: int = 2, max_tree_nodes: int = 40, print_statistics: bool = False) -> SuspensionAutomaton:
        """
        The overall loop of the random lts discovery algorithm. The loop runs until 'q' is pressed or max_steps actions
        have been done.

        Without visualization, 'q' is read with the keyboard library (needs root on Linux). With visualization, a window
        shows the tree and the hypothesis side by side; press 'q' in the window (or close it) to stop and 'p' to pause.
        In that mode the basis is promoted before each redraw, so the basis grows during the run.

        :param int state_visits_before_completion: The number of visits a state needs to have before it is called complete.
        :param bool visualize: Whether to show the live view of the tree and the hypothesis.
        :param float redraw_interval: The minimal number of seconds between two redraws.
        :param int | None max_steps: The maximal number of actions, or None to run until stopped.
        :param int depth_below_frontier: The number of tree levels drawn below the deepest frontier node.
        :param int max_tree_nodes: The maximal number of tree nodes drawn; the drawn depth is lowered until it fits.
        :return SuspensionAutomaton: The hypothesis at the end of the run.
        """
        start = perf_counter()
        paused_time = 0.0
        current_node = self.observation_tree.root
        step = 0
        action = "-"

        view = None
        if visualize:
            from aalpy.learning_algs.non_deterministic.DiscoveryVisualizer import LiveDiscoveryView
            view = LiveDiscoveryView(redraw_interval, max_tree_nodes)

            def stop_requested() -> bool:
                return view.stop_requested
        else:
            def stop_requested() -> bool:
                return self.stop_requested

        model_learned_check_done = False

        # The actual overall loop of the algorithm
        while not stop_requested() and (max_steps is None or step < max_steps):
            suggested_trace = self.suggest_trace(current_node)

            if suggested_trace:
                current_node, _ = self.do(current_node, suggested_trace)

            decision = self.calculate_stochastic_current_policy_action(current_node)
            current_node, action = self.do_action(current_node, decision)

            if current_node.nr_of_node_out_steps() == state_visits_before_completion:
                current_node.mark_complete()

            step += 1

            if not model_learned_check_done and self.model_is_learned():
                model_learned_check_done = True
                self.statistics[MODEL_IS_LEARNED_NAME] = 1.
                self.statistics[REQUIRED_OUTPUTS_NAME] = self.statistics[DECISION_OUTPUT_NAME]
                self.statistics[REQUIRED_INPUTS_NAME] = self.statistics[DECISION_INPUT_NAME]
                self.statistics[REQUIRED_RESETS_NAME] = self.statistics[DECISION_RESET_NAME]
                self.statistics[REQUIRED_NR_OF_TREE_STATES] = self.observation_tree.get_nr_of_states()
                self.statistics[REQUIRED_RUNTIME] = round(perf_counter() - start - paused_time, 2)
                break


            if view is not None and (view.should_redraw() or view.paused):
                self._draw(view, step, action, current_node, depth_below_frontier)
                paused_time += view.wait_while_paused()

        # Creating the hypothesis
        if view is not None:
            hypothesis = self._draw(view, step, action, current_node, depth_below_frontier)
        else:
            hypothesis = self.observation_tree.build_hypothesis(random_frontier_merges=True, allow_partial=True)
        end = perf_counter()

        # Gathering statistics
        self.statistics[NR_OF_HYPOTHESIS_STATES_NAME] = len(hypothesis.states)
        self.statistics[RUN_TIME_NAME] = round(end - start - paused_time, 2)
        self.statistics[NR_OF_TREE_STATES_NAME] = self.observation_tree.get_nr_of_states()

        # Printing statistics, if requested
        if print_statistics:
            self.print_statistics()

        if view is not None:
            view.close()


        return hypothesis


if __name__ == "__main__":
    DOT_MODELS_DIR_LTS = Path(__file__).resolve().parents[3] / 'DotModels' / 'lts'

    # lts = load_automaton_from_file(DOT_MODELS_DIR_LTS / 'coffeeTeaMachine.dot', automaton_type='lts')
    lts = load_automaton_from_file(DOT_MODELS_DIR_LTS / 'TCP.dot', automaton_type='lts')
    # lts = volpato_tretmans_2_iots()
    sul = LtsRandomSUL(lts)

    learning_alg = RandomLtsDiscovery(lts.get_input_alphabet(), sul, lts)

    learning_alg.run(200, visualize=True, print_statistics=True)
