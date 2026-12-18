# A learning algorithm which discovers an LTS by randomly choosing between the actions 'try output', 'try input' and 'stop discovering'.
from enum import Enum
from random import choice
from time import perf_counter
from pathlib import Path
import numpy as np
from itertools import combinations
from sys import maxsize


from aalpy.utils import load_automaton_from_file
from aalpy.automata import Lts, SuspensionAutomaton, In
from aalpy.oracles import PerfectKnowledgeLtsOracle
from aalpy.SULs import LtsRandomSUL
from aalpy.learning_algs.non_deterministic.LtsObservationTree import LtsObservationTree, LtsNode
from aalpy.utils import save_automaton_to_file
from aalpy.utils.BenchmarkLtsModels import volpato_tretmans_2_iots, non_deterministic_example, mqtt_broker, unstable_sul, volpato_tretmans_1_iots
from aalpy.automata.Lts import Trace, Out, In, Label

INFINITY = maxsize
NEG_INFINITY = -INFINITY - 1

DECISION_INPUT_NAME             = "input_decisions"
DECISION_OUTPUT_NAME            = "output_decisions"
DECISION_RESET_NAME             = "reset_decisions"
DECISION_PROMOTION_NAME         = "promotion_decisions"
NR_OF_STEPS                     = "nr_of_steps"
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



class Decision(str, Enum):
    DO_OUTPUT = "do_output"
    DO_INPUT = "do_input"
    RESET = "reset"

    def __str__(self) -> str:
        return self.value

class RandomLtsDiscovery():
    """
    The wrapper class for the Random LTS Discovery algorithm
    """

    def __init__(self, alphabet: list[In], sul: LtsRandomSUL, model_under_learning: Lts, out_steps_before_complete: int) -> None:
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
        self.out_steps_before_complete = out_steps_before_complete

        self.statistics = {
            DECISION_INPUT_NAME: .0,
            DECISION_OUTPUT_NAME: .0,
            DECISION_RESET_NAME: .0,
            DECISION_PROMOTION_NAME: .0,
            NR_OF_STEPS: .0,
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
        """
        Returns the statistics of the current run

        :return dict[str, float]: the statistics
        """
        return self.statistics

    def do_output(self, current_node: LtsNode) -> tuple[LtsNode, Out]:
        """
        Requests one output from the sul via an output query. If the current node then has more node_out_steps then 'out_steps_before_complete'
        we mark that node complete. If the node was complete, but an additional output has been found, we do a reset of the basis.
        If the node has just become complete, the promotion rule is applied, since completeness can make frontier nodes apart
        from basis nodes.

        :param LtsNode current_node: The current node where we request an output for.
        :return tuple[LtsNode, Out]: A tuple with as first element the successor of the current node, and as second element the output label of
                                    which the successor node is a target of. 
        """
        self.statistics[DECISION_OUTPUT_NAME] += 1
        output = self.sul.query()

        # Checks if the current node was already complete, while another output is found.
        # If this is the case, the basis is not valid anymore, and we do a reset of the basis.
        was_complete = current_node.is_complete
        current_node.add_node_out_step()
        if self.out_steps_before_complete <= current_node.nr_of_node_out_steps():
            current_node.mark_complete()

        if was_complete and (output not in current_node.outputs()):
            self.statistics[BASIS_RESET_NAME] += 1
            self.observation_tree.reset_basis()

        next_node = current_node.extend_and_get(output)

        if not was_complete and current_node.is_complete:
            self.do_promotion()

        return next_node, output

    def do_input(self, current_node: LtsNode, input_label: In) -> LtsNode:
        """
        Does an input transition to the next node in the tree.

        :param LtsNode current_node: the node where we do an input transition from.
        :param In input_label: the input label that we perform
        :return LtsNode: The node in the tree after a 'input_label' transition from 'current_node'.
        """
        self.statistics[DECISION_INPUT_NAME] += 1
        self.sul.step(input_label)
        current_node.add_node_input_step()
        return current_node.extend_and_get(input_label)

    def do_reset(self):
        """
        Does a reset of the SUL
        """
        self.statistics[DECISION_RESET_NAME] += 1
        self.sul.pre()

    def do_promotion(self) -> None:
        """
        Applies the promotion rule on the observation tree until nothing is promoted anymore. A promotion creates new frontier
        nodes, which may already be apart from all basis nodes.
        """
        while self.observation_tree.promotion_rule():
            pass
        self.statistics[DECISION_PROMOTION_NAME] += 1

    def do_action(self, current_node: LtsNode, decision: Decision, chosen_input: In | None = None) -> tuple[LtsNode, Label | Decision]:
        """
        Gets an action:
        - DO_INPUT: Does one input from the current state
        - DO_OUTPUT: Requests one output from the current state
        - RESET: Resets the sul to the initial state.

        Adds the result to the tree, and returns the next node.

        :param LtsNode current_node: The current to do the action from.
        :param Decision decision: The decision made.
        :param In | None chosen_input: The input to do for DO_INPUT, or None to pick a random one.
        :return tuple[LtsNode, Label | Decision]: The next node for the next decision, and the executed step: the input,
                                                  the observed output, or Decision.RESET.
        """
        match decision:
            case Decision.DO_INPUT:
                if chosen_input is None:
                    chosen_input = choice(self.alphabet)
                return self.do_input(current_node, chosen_input), chosen_input
            case Decision.DO_OUTPUT:
                return self.do_output(current_node)
            case Decision.RESET:
                self.do_reset()
                return self.observation_tree.root, Decision.RESET
            case _:
                raise ValueError("Decision not implemented.")

    def _current_hypothesis(self) -> SuspensionAutomaton:
        """
        Builds the (possibly partial) hypothesis of the current tree. 

        :return SuspensionAutomaton: The hypothesis, without the input transitions that are not yet enabled in the basis.
        """
        return self.observation_tree.build_hypothesis(random_frontier_merges=True, allow_partial=True)

    def _draw(self, view, step: int, action: str, current_node: LtsNode, depth_below_frontier: int,
              pending: str = "", hypothesis: SuspensionAutomaton | None = None) -> SuspensionAutomaton:
        """
        Draws the current tree and hypothesis in the live view.

        In the focused view only the basis, the frontier, the current node and its children are drawn (with their
        ancestors); all other subtrees are collapsed. In the full view the tree is drawn up to a depth below the
        frontier, lowered until at most view.max_tree_nodes nodes are drawn.

        :param LiveDiscoveryView view: The view to draw in.
        :param int step: The number of actions done so far.
        :param str action: The description of the last action.
        :param LtsNode current_node: The node the algorithm is currently at, which gets highlighted.
        :param int depth_below_frontier: The number of tree levels drawn below the deepest frontier node.
        :param str pending: A description of the step that will be done next.
        :param SuspensionAutomaton | None hypothesis: The hypothesis to draw, or None to build the current one.
        :return SuspensionAutomaton: The hypothesis that was drawn.
        """
        if hypothesis is None:
            hypothesis = self._current_hypothesis()
        tree = self.observation_tree

        if view.focus:
            focus = set(tree.basis) | set(tree.get_frontier()) | {current_node} | set(current_node.successors.values())
            tree_dot = tree.to_dot(highlight={current_node}, focus=focus)
            view_description = "focused"
        else:
            max_depth = tree.get_frontier_depth() + depth_below_frontier
            while max_depth > 0 and tree.get_nr_of_states(max_depth) > view.max_tree_nodes:
                max_depth -= 1
            tree_dot = tree.to_dot(highlight={current_node}, max_depth=max_depth)
            view_description = f"full, to depth {max_depth}"

        status = (f"step {step}  |  last action: {action}  |  tree: {tree.get_nr_of_states()} nodes ({view_description})  "
                  f"|  basis: {len(tree.basis)}  |  hypothesis: {len(hypothesis.states)} states")
        view.draw(tree_dot, save_automaton_to_file(hypothesis, file_type='string'), status, pending)
        return hypothesis

    def request_stop(self):
        """
        Requests a stop of the algorithm.
        """
        self.stop_requested = True

    def model_is_learned(self) -> Trace | bool:
        """
        Checks with a PerfectKnowledgeOracle if the current hypothesis is trace equivalent to the SUL.
        """
        try:
            hypothesis = self.observation_tree.build_hypothesis()
            cex = self.oracle.find_cex(hypothesis)
            if cex is None:
                return True
            return cex
        except AssertionError:
            return False

    def softmax_decisions(self, x: dict[Decision, float]) -> dict[Decision, float]:
        """
        Softmaxes the values of a given dict. i.e. distributes the values of the dict such that they sum up to 1.

        :param dict[Decision, float] x: The dict of which the values need to be softmaxed.
        :return dict[Decision, float]: The softmaxed dict.
        """
        keys = list(x.keys())
        values = np.array(list(x.values()), dtype=float)
        e = np.exp(values - values.max())
        probs = e / e.sum()
        return dict(zip(keys, probs.tolist()))

    def collect_identification_witnesses(self, node: LtsNode) -> set[Trace] | None:
        """
        Collects all witnesses that could separate the current node from other basis nodes

        :param LtsNode node: The node where the potential seperating witnesses need to be known of.
        :return set[Trace] | None: Either a set of traces that are witnesses which can seperate the given node from basis nodes,
                                    or None if the node is already identified or isolated.
        """
        candidate_set = self.observation_tree.find_candidates(node)

        if len(candidate_set) < 2:
            return None

        candidate_combinations = combinations(candidate_set, 2)
        all_possible_witnesses = set()

        for lhs, rhs in candidate_combinations:
            all_possible_witnesses |= lhs.witness_list[rhs]

        return all_possible_witnesses
        

    @staticmethod
    def most_common_first_label(sequences: list[Trace]) -> Label:
        """
        Returns the label that most sequences start with.

        :param list[Trace] sequences: A non-empty list of non-empty sequences.
        :return Label: The most frequent first label.
        """
        first_labels = [sequence[0] for sequence in sequences]
        return max(set(first_labels), key=first_labels.count)

    @staticmethod
    def update_ssl(ssl: list[Trace], step: Label) -> list[Trace]:
        """
        Keeps the separating sequences that start with the executed step, without that first step.
        Sequences that are executed completely are removed.

        :param list[Trace] ssl: The current separating sequence list.
        :param Label step: The label that has just been executed (for an output: the observed output).
        :return list[Trace]: The separating sequence list after the step.
        """
        return [sequence[1:] for sequence in ssl if sequence[0] == step and sequence[1:]]

    def calculate_new_ssl(self) -> list[Trace]:
        """
        Calculates the separating sequence list from the root: for every frontier node, its access sequence followed by
        every witness that can separate two of its candidate basis nodes. The list can contain duplicates across frontier
        nodes, such that a label which starts more separating sequences gets a higher weight.

        :return list[Trace]: The new separating sequence list.
        """
        ssl = []
        for frontier_node in self.observation_tree.get_frontier():
            witnesses = self.collect_identification_witnesses(frontier_node)
            if not witnesses:
                continue
            access_sequence = self.observation_tree.get_access_sequence(frontier_node)
            ssl.extend(access_sequence + witness for witness in witnesses)

        return ssl

    @staticmethod
    def update_twins(twins: set[LtsNode] | None, step: Label) -> set[LtsNode] | None:
        """
        Moves every twin along the executed step. The twin of a candidate basis node b is the node b·p, where p is the path
        walked since the frontier node. A twin is dropped when the step is an output and the twin is complete without
        that output: then its candidate is apart from the frontier node. If a twin cannot follow the step without being
        apart, the twins can never become empty on this walk anymore, so tracking stops (None is returned).

        :param set[LtsNode] | None twins: The current twins, or None if not tracking.
        :param Label step: The label that has just been executed (for an output: the observed output).
        :return set[LtsNode] | None: The twins after the step, or None if not tracking.
        """
        if twins is None:
            return None

        new_twins = set()
        for twin in twins:
            if twin.is_enabled(step):
                new_twins.add(twin.successors[step])
            elif isinstance(step, Out) and twin.is_complete:
                continue
            else:
                return None

        return new_twins

    def do_separating_sequence_step(self, current_node: LtsNode, ssl: list[Trace]) -> tuple[LtsNode, Label]:
        """
        Performs the most frequent first label of the separating sequence list. For an output label an output query is
        done, which may result in another output.

        :param LtsNode current_node: The node to do the step from.
        :param list[Trace] ssl: The non-empty separating sequence list.
        :return tuple[LtsNode, Label]: The next node and the executed label (for an output: the observed output).
        """
        step = self.most_common_first_label(ssl)
        if isinstance(step, In):
            return self.do_input(current_node, step), step
        return self.do_output(current_node)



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

    def calculate_reset_weight(self, current_node: LtsNode, previous_decision: Decision | None) -> int:
        """
        Calculates the weight for choosing to now reset.

        :param LtsNode current_node: the node where we are now
        :return int: The weight of choosing reset now.
        """
        if previous_decision == Decision.RESET:
            return NEG_INFINITY

        if current_node in self.observation_tree.basis:
            return NEG_INFINITY

        return self.observation_tree.frontier_distance(current_node)
        
        
        
    def calculate_stochastic_current_action(self, current_node: LtsNode, previous_decision: Decision | None, print_probs: bool = False) -> Decision:
        """
        Calculates the local best policy action to do with current information

        :return list[Decision]: Current best actions to take.
        """
        decisions = {
            Decision.DO_INPUT: 1.,
            Decision.DO_OUTPUT: 1.,
            Decision.RESET: 1.,
        }

        decisions[Decision.RESET] = self.calculate_reset_weight(current_node, previous_decision)

        # A stable node can only have quiescence as an output. Therefore we do not need to do an output query in a stable state.
        decisions[Decision.DO_OUTPUT] = NEG_INFINITY if current_node.is_stable else 1.

        decisions = self.softmax_decisions(decisions)

        if print_probs:
            probs_string = "decision probs:\t"
            for decision, prob in decisions.items():
                probs_string += f"{decision}: {prob}\t"

            print(probs_string)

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
        print(f"│ {'Random Lts Discovery'.center(width)} │")
        print(f"├{'─' * (width + 2)}┤")
        for k, v in rows:
            print(f"│ {k.ljust(key_w)} : {v.rjust(val_w)} │")
        print(f"└{'─' * (width + 2)}┘")


    def run(self, visualize: bool = False, redraw_interval: float = 0.5,
            max_steps: int | None = None, depth_below_frontier: int = 2, max_tree_nodes: int = 40, print_statistics: bool = False,
            step_by_step: bool = False) -> SuspensionAutomaton:
        """
        The overall loop of the random lts discovery algorithm. The loop runs until 'q' is pressed or max_steps actions
        have been done.

        Without visualization, 'q' is read with the keyboard library (needs root on Linux). With visualization, a window
        shows the tree and the hypothesis side by side; press 'q' in the window (or close it) to stop and 'p' to switch
        between step mode and running freely. In step mode the view pauses before every suggested trace and every
        decision, showing it as the next step; press 'n' or space to perform it.

        :param bool visualize: Whether to show the live view of the tree and the hypothesis.
        :param bool step_by_step: Whether the live view starts in step mode.
        :param float redraw_interval: The minimal number of seconds between two redraws.
        :param int | None max_steps: The maximal number of actions, or None to run until stopped.
        :param int depth_below_frontier: The number of tree levels drawn below the deepest frontier node.
        :param int max_tree_nodes: The maximal number of tree nodes drawn; the drawn depth is lowered until it fits.
        :return SuspensionAutomaton: The hypothesis at the end of the run.
        """
        start = perf_counter()
        paused_time = 0.0
        current_node = self.observation_tree.root
        action = "-"

        view = None
        if visualize:
            from aalpy.learning_algs.non_deterministic.DiscoveryVisualizer import LiveDiscoveryView
            view = LiveDiscoveryView(redraw_interval, max_tree_nodes, start_paused=step_by_step)

            def stop_requested() -> bool:
                return view.stop_requested
        else:
            def stop_requested() -> bool:
                return self.stop_requested

        def checkpoint(pending: str) -> None:
            """Shows the pending step in the view and, in step mode, waits until the user performs it."""
            nonlocal paused_time
            if view is None or not (view.paused or view.redraw_requested or view.should_redraw()):
                return
            view.redraw_requested = False
            hypothesis = self._draw(view, int(self.statistics[NR_OF_STEPS]), action, current_node, depth_below_frontier, pending)
            paused_time += view.wait_for_step()
            # Switching between the focused and the full tree redraws the same state, with the same hypothesis.
            while view.redraw_requested and not view.stop_requested:
                view.redraw_requested = False
                self._draw(view, int(self.statistics[NR_OF_STEPS]), action, current_node, depth_below_frontier, pending, hypothesis)
                paused_time += view.wait_for_step()


        # The actual overall loop of the algorithm
        model_learned_check_done = False
        previous_decision: Decision | None = None
        # The twins of the candidates of the last visited frontier node, or None if not tracking (see update_twins).
        twins: set[LtsNode] | None = None
        # The separating sequence list: the sequences from the current node that can still separate candidates.
        ssl: list[Trace] = []
        while not stop_requested() and (max_steps is None or int(self.statistics[NR_OF_STEPS]) < max_steps):

            # All candidates of the last frontier node turned out apart from it, so it can be promoted.
            if twins is not None and len(twins) == 0:
                checkpoint("PROMOTION")
                if stop_requested():
                    break
                self.do_promotion()
                twins = None

            # Arrived at a frontier node: its candidate basis nodes are the starting twins.
            if self.observation_tree.is_in_frontier(current_node):
                twins = self.observation_tree.find_candidates(current_node)

            if ssl:
                checkpoint(f"SSL {self.most_common_first_label(ssl)}")
                if stop_requested():
                    break
                current_node, step = self.do_separating_sequence_step(current_node, ssl)
                ssl = self.update_ssl(ssl, step)
                previous_decision = None
            else:
                decision = self.calculate_stochastic_current_action(current_node, previous_decision, visualize)
                previous_decision = decision
                chosen_input = choice(self.alphabet) if decision == Decision.DO_INPUT else None
                checkpoint(f"{decision}" + (f" {chosen_input}" if chosen_input is not None else ""))
                if stop_requested():
                    break
                current_node, step = self.do_action(current_node, decision, chosen_input)

            if isinstance(step, Decision):  # only RESET is returned as a Decision
                twins = None
                ssl = self.calculate_new_ssl()
            else:
                twins = self.update_twins(twins, step)

            action = str(step)
            self.statistics[NR_OF_STEPS] += 1


            # Check if model is already learned

            cex = self.model_is_learned()
            if cex == True:
                model_learned_check_done = True
                self.statistics[MODEL_IS_LEARNED_NAME] = 1.
                self.statistics[REQUIRED_OUTPUTS_NAME] = self.statistics[DECISION_OUTPUT_NAME]
                self.statistics[REQUIRED_INPUTS_NAME] = self.statistics[DECISION_INPUT_NAME]
                self.statistics[REQUIRED_RESETS_NAME] = self.statistics[DECISION_RESET_NAME]
                self.statistics[REQUIRED_NR_OF_TREE_STATES] = self.observation_tree.get_nr_of_states()
                self.statistics[REQUIRED_RUNTIME] = round(perf_counter() - start - paused_time, 2)
                break
            elif visualize and cex == False:
                print(f"Cannot create a hypothesis yet")
            elif visualize:
                print(f"cex: {cex}")


        # Creating the hypothesis
        if view is not None:
            hypothesis = self._draw(view, int(self.statistics[NR_OF_STEPS]), action, current_node, depth_below_frontier,
                                    "MODEL LEARNED" if model_learned_check_done else "DONE")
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
    # lts = load_automaton_from_file(DOT_MODELS_DIR_LTS / 'TCP.dot', automaton_type='lts')
    lts = load_automaton_from_file(DOT_MODELS_DIR_LTS / 'APOLLO3BLUE.dot', automaton_type='lts')
    # lts = unstable_sul()
    # lts = mqtt_broker()
    # lts = volpato_tretmans_2_iots()
    # lts = volpato_tretmans_1_iots()
    # lts = non_deterministic_example()
    sul = LtsRandomSUL(lts)

    learning_alg = RandomLtsDiscovery(lts.get_input_alphabet(), sul, lts, 200)

    learning_alg.run(print_statistics=True)
