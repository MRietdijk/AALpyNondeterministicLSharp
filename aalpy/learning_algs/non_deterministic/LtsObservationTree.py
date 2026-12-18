# Observation tree of non-deterministic L#, learning a suspension automaton of an LTS through apartness.
from collections import deque
from itertools import combinations
from random import choice
from collections import defaultdict
from sys import maxsize
import numpy as np

from aalpy.automata import LtsState, SuspensionAutomaton, In, Out, QUIESCENCE
from aalpy.automata.Lts import Label, Tau, Trace
from aalpy.base import Oracle
from aalpy.SULs import LtsCompleteSUL

PROMOTION_NAME                  = "promotion"
INPUT_EXTENSION_NAME            = "input_extension"
OUTPUT_EXTENSION_NAME           = "output_extension"
IDENTIFICATION_NAME             = "identification"
STABILITY_NAME                  = "stability"
CONFLICT_PROCESSING_NAME        = "conflict_processing"
QUIESCENCE_REDUCIBILITY_NAME    = "quiescence_reducibility"
EQUIVALENCE_CHECKING_NAME       = "equivalence_checking"

class LtsNode:
    """
    Single node of the observation tree for an LTS storing its labels
    to successors and its parent
    """

    _id_counter = 0

    def __init__(self, parent: 'LtsNode | None' = None, incomming_transition_label: Label | None = None, is_stable: bool = False, is_complete: bool = False) -> None:
        """
        The constructor of an LTS observation tree node.

        :param 'Lts | None' parent: the predicessor node of this node. Can be None if this node is the root.
        :param 'Label | None' incomming_transition_label: The label of the transition from the parent to this node. Can be non if the node is the root.
        :param bool is_stable: The boolean indicating if the node is stable or not. A node is called stable, if it has a quiescence self loop.
        :param bool is_complete: The boolean indicating if the node is complete or not. A node is complete if it enables all possible outputs in the tree.
        """
        LtsNode._id_counter += 1
        self.id: int = LtsNode._id_counter
        self.successors: dict[Label, LtsNode] = {}
        self.parent: LtsNode | None = parent
        self.incomming_transition_label = incomming_transition_label
        self.is_complete:bool = is_complete
        self.is_stable = is_stable
        self.node_out_steps = 0
        self.node_input_steps = 0
        self.witness_list: dict[LtsNode, set[Trace]] = defaultdict(set)

    def extend_and_get(self, label: Label) -> 'LtsNode':
        """
        If the current label does not point to an already existing successor, the successor node is created and returned.
        Otherwise we return the already existting node.

        :param Label label: The label of the edge which points to the successor of the node.
        :return LtsNode: The successor node after the label transition.
        """
        if label not in self.successors:
            if label == QUIESCENCE:
                    child = LtsNode(parent=self, incomming_transition_label=label, is_stable=True, is_complete=True)
                    self.successors[label] = child
                    child.successors[label] = child
            else:
                child = LtsNode(parent=self, incomming_transition_label=label)
                self.successors[label] = child

        return self.successors[label]

    def is_enabled(self, label : Label) -> bool:
        """
        Checks if a label is already defined as an edge to a successor node.

        :return bool: True if an edge exists with the current label, false otherwise.
        """
        return label in self.successors.keys()

    def get_nr_of_successors(self) -> int:
        """
        Returns the number of successors of this state.

        :return int: The number of successor states.
        """
        nr_of_successors = 1
        for successor in self.successors.values():
            if successor is self:
                continue
            nr_of_successors += successor.get_nr_of_successors()
        return nr_of_successors

    def get_successor(self, label: Label) -> 'LtsNode | None':
        """
        Returns an successor after the label *only* if one exists, otherwise None is returned.

        :param Label label: The label to check if there is already an edge defined for it. 
        :return LtsNode | None: The resulting successor or Nothing.
        """
        if label not in self.successors:
            return None
        return self.successors[label]

    def nr_of_state_visits(self) -> int:
        return self.node_input_steps + self.node_out_steps

    def outputs(self) -> set[Out]:
        """
        Returns all enabled output labels for a node.

        :return set[Out]: The set of resulting outputs. Can be empty.
        """
        return {l for l in self.successors if isinstance(l, Out)}

    def inputs(self) -> set[In]:
        """
        Returns all enabled inputs for this node.

        :return set[In]: The set of resulting inputs. Can be empty.
        """
        return {l for l in self.successors if isinstance(l, In)}

    def mark_complete(self) -> None:
        """
        Marks a node as complete, which means that all possible outputs for this node has been added as an edge.
        i.e. after the access sequence to this node in the corresponding SUL, no new outputs can be added to the tree.
        """
        self.is_complete = True

    def get_witness(self, node: 'LtsNode') -> Trace | None:
        """
        Returns the apartness witness between 'self' and the parameter 'node'.
        If no witness exists (i.e. the nodes are not apart), None is returned.

        :param LtsNode node: The other node which will be checked against self for a apartness witness.
        :return Trace | None: The apartness witness between 'self' and 'node', or None if 'self' and 'node' are not apart.
        """

        if node.is_complete and not self.outputs() <= node.outputs():
            witnesses = self.outputs() - node.outputs()
            self.witness_list[node] |= {(w,) for w in witnesses}
            node.witness_list[self] |= {(w,) for w in witnesses}
            return (choice(list(witnesses)),)

        if self.is_complete and not node.outputs() <= self.outputs():
            witnesses = node.outputs() - self.outputs()
            self.witness_list[node] |= {(w,) for w in witnesses}
            node.witness_list[self] |= {(w,) for w in witnesses}
            return (choice(list(witnesses)),)

        common_extensions = set(self.successors.keys()) & set(node.successors.keys())

        if self.is_stable and node.is_stable:
            common_extensions = common_extensions - {QUIESCENCE}

        for extension in common_extensions:
            child_node_1 = self.successors[extension]
            child_node_2 = node.successors[extension]

            partial_witness = child_node_1.get_witness(child_node_2)

            if partial_witness != None:
                partial_witness = (extension,) + partial_witness
                self.witness_list[node].add(partial_witness)
                node.witness_list[self].add(partial_witness)
                return partial_witness

        return None


    def is_apart_from(self, node: 'LtsNode') -> bool:
        """
        Returns a boolean if a 'node' in the tree is apart from 'self'.

        :param LtsNode node: The node which is checked against 'self' if it is apart from it.
        :return bool: A boolean indicatiing if the parameter node is apart from self.
        """
        return self.get_witness(node) != None

    def add_node_out_step(self):
        self.node_out_steps += 1

    def nr_of_node_out_steps(self):
        return self.node_out_steps

    def add_node_input_step(self):
        self.node_input_steps += 1

    def nr_of_node_input_steps(self):
        return self.node_input_steps

    def nr_of_node_steps(self):
        return self.node_input_steps + self.node_out_steps

    def nr_of_predecessors(self):
        if not self.parent:
            return 0
        return 1 + self.parent.nr_of_predecessors()

    def reset_witness_list(self):
        self.witness_list = defaultdict(set)
        successors = self.successors.values()
        if self.is_stable:
            successors = [s for s in successors if s is not self]

        for successor in successors:
            successor.reset_witness_list()

    def __repr__(self):
        """
        The representation string for a node.

        :return str: The representation.
        """
        return f"LtsNode({self.id}, {list(self.successors)})"



class LtsObservationTree:

    def __init__(self, input_labels: set[In], sul: LtsCompleteSUL, oracle: Oracle) -> None:
        """
        The constructor of the LTS observation tree.

        :param set[In] input_labels: The set of available input labels to query the SUL with.
        :param LtsCompleteSUL sul: The System Under Learning object to query the LTS with output queries.
        :param Oracle oracle: The oracle object to make equivalence queries with. 
        """
        self.sul = sul
        self.input_labels: set[In] = input_labels
        self.oracle = oracle
        self.root = LtsNode()
        self.basis = {self.root}
        
        self.statistics: dict[str, int|float] = {
            PROMOTION_NAME:                 0,
            INPUT_EXTENSION_NAME:           0,
            OUTPUT_EXTENSION_NAME:          0,
            IDENTIFICATION_NAME:            0,
            STABILITY_NAME:                 0,
            CONFLICT_PROCESSING_NAME:       0,
            QUIESCENCE_REDUCIBILITY_NAME:   0,
            EQUIVALENCE_CHECKING_NAME:      0,
        }

        self.state_to_tree_node: dict[LtsState, LtsNode] = dict()

    def get_nr_of_states(self, max_depth: int | None = None) -> int:
        """
        Returns the number of states in the tree.

        :param int | None max_depth: If given, only states with a depth of at most max_depth are counted.
        :return int: The number of states in the tree.
        """
        if max_depth is None:
            return self.root.get_nr_of_successors()

        count = 0
        level = [self.root]
        for _ in range(max_depth + 1):
            if not level:
                break
            count += len(level)
            level = [child for node in level for child in node.successors.values() if child is not node]
        return count

    def get_current_stats(self) -> dict[str, int|float]:
        """
        Returns the current statistics of the tree, sul and oracle.

        :return dict[str, int|float]: The dictionary with keys as the names of the metrics, and values as the measurements.
        """
        new_statistics = self.statistics.copy()

        hypothesis = self.build_hypothesis()

        new_statistics['output_query_calls'] = self.sul.num_queries
        new_statistics['equivalence_query_calls'] = self.oracle.num_queries
        new_statistics['nr_of_tree_states'] = self.get_nr_of_states()
        new_statistics['nr_of_hypothesis_states'] = len(hypothesis.states)

        return new_statistics


    def insert_observation(self, trace: Trace) -> None:
        """
        Enables the observed trace in the tree.

        :param Trace trace: The observation as a trace from the SUL.
        """
        current_node = self.root
        for label in trace:
            current_node = current_node.extend_and_get(label)

    def tree_after(self, trace: Trace) -> LtsNode | None:
        """
        The function to access a node after the given trace.

        :param Trace trace: The access sequence of a particular node to get.
        :return LtsNode | None: The resulting node after 'trace', or None if the trace is not defined in the tree.
        """
        return self.state_after(self.root, trace)

    def state_after(self, node: LtsNode, trace: Trace) -> LtsNode | None:
        current_node = node
        for label in trace:
            successor_node = current_node.get_successor(label)
            if successor_node is None:
                return None
            current_node = successor_node

        return current_node

    def get_access_sequence(self, to_node: LtsNode) -> Trace:
        """
        Returns the trace which points to the given node.

        :param LtsNode to_node: The node to get the access sequence from.
        :return Trace: The trace in the tree to the node.
        """
        access_sequence = []
        current_node = to_node

        while current_node != self.root:
            if current_node is None:
                raise ValueError("'None' has no parent. Cannot retrieve the access sequence for 'None'")
            access_sequence.append(current_node.incomming_transition_label)
            current_node = current_node.parent

        return tuple(reversed(access_sequence))

    def get_frontier(self) -> set[LtsNode]:
        """
        Calculates which states are currently the frontier from the basis, and returns the set of resulting frontier states.

        :return set[LtsNode]: The set of frontier states in the tree.
        """
        frontier_nodes = set()
        for basis_node in self.basis:
            frontier_nodes = frontier_nodes | set(basis_node.successors.values())

        return frontier_nodes - self.basis

    def get_frontier_depth(self) -> int:
        """
        Returns the depth of the deepest frontier node, or 0 if there is no frontier yet.

        :return int: The maximal length of the access sequence of a frontier node.
        """
        return max((len(self.get_access_sequence(node)) for node in self.get_frontier()), default=0)

    def to_dot(self, highlight: set[LtsNode] | None = None, max_depth: int | None = None,
               focus: set[LtsNode] | None = None) -> str:
        """
        Returns the observation tree as a Graphviz dot string. Nodes are named t_<id> after their node id,
        complete nodes are marked with ✓, the number of out steps of a node is shown on a second line of its label
        as 'out: k', basis nodes are bold, frontier nodes dashed and highlighted nodes filled.

        If max_depth is given, nodes deeper than max_depth are not drawn. Every subtree that is cut off is replaced by
        a grey placeholder node labelled '… (n)', where n is the number of hidden nodes. A placeholder is highlighted
        when it hides a highlighted node.

        If focus is given, only the focus nodes and their ancestors are drawn. All other children of a drawn node are
        grouped into a single grey placeholder node labelled '… (n)', where n is the number of hidden nodes, with one
        edge labelled '+k', where k is the number of hidden branches.

        :param set[LtsNode] highlight: The set of states to highlight as filled in the dot visualization.
        :param int | None max_depth: The maximal depth of drawn nodes, or None to draw the whole tree.
        :param set[LtsNode] | None focus: The nodes to focus on, or None to draw every node.
        :return str: The dot script as a string.
        """
        highlight = highlight or set()
        frontier = self.get_frontier()

        names: dict[LtsNode, str] = {self.root: f"t_{self.root.id}"}
        depth: dict[LtsNode, int] = {self.root: 0}
        order = [self.root]
        cut_off: list[LtsNode] = []

        # The focus nodes together with their ancestors, which are the only nodes drawn in focus mode.
        kept: set[LtsNode] | None = None
        if focus is not None:
            kept = set()
            for node in focus:
                current: LtsNode | None = node
                while current is not None and current not in kept:
                    kept.add(current)
                    current = current.parent
        hidden: dict[LtsNode, list[LtsNode]] = dict()

        queue = deque([self.root])
        while queue:
            node = queue.popleft()
            for label in sorted(node.successors, key=str):
                child = node.successors[label]
                if child in names:
                    continue
                if kept is not None and child not in kept:
                    hidden.setdefault(node, []).append(child)
                    continue
                if max_depth is not None and depth[node] >= max_depth:
                    cut_off.append(child)
                    continue
                names[child] = f"t_{child.id}"
                depth[child] = depth[node] + 1
                order.append(child)
                queue.append(child)

        # Every highlighted node together with its ancestors, so a placeholder hiding a highlighted node can be found.
        highlighted_paths: set[LtsNode] = set()
        for node in highlight:
            current = node
            while current is not None and current not in highlighted_paths:
                highlighted_paths.add(current)
                current = current.parent

        def escape(text: str) -> str:
            return text.replace('\\', '\\\\').replace('"', '\\"')

        lines = ["digraph ObservationTree {", "    rankdir=TB;", "    node [shape=circle];"]
        for node in order:
            label = names[node] + (" ✓" if node.is_complete else "")
            styles = []
            if node in self.basis:
                styles.append("bold")
            elif node in frontier:
                styles.append("dashed")
            attributes = [f'label="{escape(label)}\\nout: {node.nr_of_node_out_steps()}"']
            if node in highlight:
                styles.append("filled")
                attributes.append('fillcolor="lightblue"')
            if styles:
                attributes.append(f'style="{",".join(styles)}"')
            lines.append(f'    {names[node]} [{", ".join(attributes)}];')

        for child in cut_off:
            attributes = [f'label="… ({child.get_nr_of_successors()})"', 'shape=box', 'color=grey', 'fontcolor=grey']
            if child in highlighted_paths:
                attributes += ['style="dashed,filled"', 'fillcolor="lightblue"']
            else:
                attributes.append('style=dashed')
            lines.append(f'    p_{child.id} [{", ".join(attributes)}];')

        for parent, children in hidden.items():
            nr_hidden = sum(child.get_nr_of_successors() for child in children)
            attributes = [f'label="… ({nr_hidden})"', 'shape=box', 'color=grey', 'fontcolor=grey']
            if any(child in highlighted_paths for child in children):
                attributes += ['style="dashed,filled"', 'fillcolor="lightblue"']
            else:
                attributes.append('style=dashed')
            lines.append(f'    h_{parent.id} [{", ".join(attributes)}];')

        for node in order:
            hidden_children = hidden.get(node, [])
            for label in sorted(node.successors, key=str):
                child = node.successors[label]
                if child in names:
                    target = names[child]
                elif child in hidden_children:
                    continue
                else:
                    target = f"p_{child.id}"
                lines.append(f'    {names[node]} -> {target} [label="{escape(str(label))}"];')
            if hidden_children:
                lines.append(f'    {names[node]} -> h_{node.id} [label="+{len(hidden_children)}", color=grey, fontcolor=grey, style=dashed];')

        lines.append("}")
        return "\n".join(lines) + "\n"

    def save_dot(self, path: str, highlight: set[LtsNode] | None = None) -> None:
        """
        Writes the dot representation of the observation tree to path.

        :param str path: The absolute path where the dot-fule needs to be saved.
        """
        with open(path, "w", encoding="utf-8") as file:
            file.write(self.to_dot(highlight))

    def output_extension(self, node: LtsNode) -> bool:
        """
        Does one output query with the sul and appends the result to the tree. If no output has been returned from the output query,
        the node is marked complete.

        :param LtsNode node: The node to perform the output query on.
        :returns bool: A boolean indicating if the node is now complete or not.
        """
        access_sequence = self.get_access_sequence(node)
        output_set = node.outputs()

        query_result = self.sul.query(access_sequence, output_set)

        if query_result == None:
            node.mark_complete()
        else:
            node.extend_and_get(query_result)

        return query_result == None

    def do(self, node: LtsNode, witness: Trace) -> bool:
        """
        Gets a trace and a node. The function tries to enable the full trace from the given node. It can fail, which results in a complete node
        somewhere in the trace, or it can succeed which means he full trace has been enabled for the given node.

        :param LtsNode node: The beginning point in the tree from where the witness will be performed.
        :param Trace witness: The trace which needs to be checked if it can be added to the tree or not from 'node'.
        :returns bool: Indicatiing if the witness could be enabled from the node or not.
        """
        if (len(witness) == 0):
            return True
        else:
            label = witness[0]
            rest = witness[1:]

            if (node.is_enabled(label)):
                next_node = node.get_successor(label)
                if not next_node:
                    raise ValueError(f"{label} is enabled in {node}, but has no successor")
                return self.do(next_node, rest)
            elif (isinstance(label, Out)):
                if node.is_complete:
                    return False

                while (not node.is_enabled(label)):
                    b = self.output_extension(node)
                    if (b):
                        return False

                next_node = node.get_successor(label)
                if not next_node:
                    raise ValueError(f"{label} is enabled in {node}, but has no successor")
                                
                return self.do(next_node, rest)
            else:
                new_node = node.extend_and_get(label)
                return self.do(new_node, rest)

    def promotion_rule(self) -> bool:
        """
        Checks if there exists a node in the frontier which is pairwise apart from all basis nodes.
        If this is the case, the node gets added to the basis.

        :return bool: Indicates if a node has been added to the basis or not.
        """
        frontier_nodes = self.get_frontier()
        fired = False

        for frontier_node in frontier_nodes:
            apartness_dict = dict.fromkeys(self.basis, False)
            for basis_node in apartness_dict:
                if basis_node.is_apart_from(frontier_node):
                    apartness_dict[basis_node] = True

            if all(apartness_dict.values()):
                self.basis.add(frontier_node)
                self.statistics[PROMOTION_NAME] += 1
                print(f"did a promotion, now on {len(self.basis)} states")
                fired = True

        return fired



    def input_extension_rule(self) -> bool: 
        """
        Adds an input transition to a basis node if it was not enabled for that basis node. After adding the input
        transition, an output query gets called for the successor node of that input.

        :return bool: Indicates if a there was a basis node which had a disabled input. 
        """
        fired = False
        for basis_node in self.basis:
            inputs = basis_node.inputs()
            for i in self.input_labels - inputs:
                q = basis_node.extend_and_get(i)
                self.output_extension(q)
                self.statistics[INPUT_EXTENSION_NAME] += 1 
                fired = True

        return fired
                

    def output_extension_rule(self) -> bool:
        """
        Queries all outputs for a basis node, if a basis node is not complete yet.

        :returns bool: Indicates if there was a basis node which was not complete.
        """
        fired = False
        for basis_node in self.basis:
            if not basis_node.is_complete:
                b = False
                while not b:
                    b = self.output_extension(basis_node)
                
                self.statistics[OUTPUT_EXTENSION_NAME] += 1
                fired = True

        return fired
                
    def find_candidates(self, node: LtsNode) -> set[LtsNode]:
        """
        Calculates the candidate set for a particular node. i.e. finds all basis nodes which are not apart
        from a particular node.

        :param LtsNode node: The node to find the candidates for.
        :returns set[LtsNode]: The set of basis nodes which represents the candidates for 'node'.
        """
        candidates = set()
        for basis_node in self.basis:
            if not node.is_apart_from(basis_node):
                candidates.add(basis_node)

        return candidates

    def identification_rule(self) -> bool:
        """
        Finds all frontier nodes which are not identified (i.e. which have more then 1 basis node which they are not apart from). And
        performs the witness of the apartness relation between 2 basis nodes which the frontier node is not apart from. This results in the
        frontier state being apart from either one node or the other.

        :returns bool: Indicates if there was an un-identified node in the frontier.
        """
        fired = False
        for frontier_node in self.get_frontier():
            candidates = self.find_candidates(frontier_node)

            while len(candidates) > 1:
                r1, r2 = next(combinations(candidates, 2))
                witness = r1.get_witness(r2)
                if witness is None:
                    raise AssertionError(f"{r1} and {r2} are in the basis, but are not apart from each other")

                self.do(frontier_node, witness)
                self.statistics[IDENTIFICATION_NAME] += 1
                fired = True

                candidates = self.find_candidates(frontier_node)

        return fired

    def find_identifier(self, node: LtsNode) -> LtsNode | None:
        """
        Checks if a node is identified (i.e. there exists exaclty one node in the basis which is not apart from the parameter node.)
        If it is, it returns the identifying basis node, otherwise None.

        :param LtsNode node: The node to find the identifying basis node for.
        :return LtsNode | None: The identifying basis node, if the parameter node is identified. Otherwise None.
        """
        candidates = self.find_candidates(node)
        if len(candidates) == 1:
            return candidates.pop()
        else:
            return None

    def stablility_rule(self) -> bool:
        """
        Checks if the current tree will return a stable hypothesis or not. If not it will try an experiment
        on the tree which will make the hypothesis more stable.

        In other words. The hypothesis is an suspension automaton. A valid suspension automaton requires the automaton
        to be stable. This means that the state after a quiescence transition, needs the quiescent transition to be in the 
        form of a self loop.

        The only way for the hypothesis to result in a non-stable suspension automaton, is a wrong merge of a frontier node
        , which is a target of a quiescence transition, and a basis node which enables a quiescent transition to another basis node.

        This can be prevented by retrieving the witness of the merge target basis node and the quiescent successor node of that basis node,
        and trying that witness from the frontier node, which results in apartness from the basis node by weak co-transitivity.

        :returns bool: Indicates if the resulting hypothesis of the tree was unstable.
        """
        fired = False
        for q in self.basis:
            r = q.get_successor(QUIESCENCE)
            if r is None:
                continue

            q_prime = self.find_identifier(r)

            if q_prime is None:
                continue

            r_prime = q_prime.get_successor(QUIESCENCE)

            if r_prime is None:
                continue

            witness = q_prime.get_witness(r_prime)

            if witness is None:
                continue

            self.do(r, witness)
            self.statistics[STABILITY_NAME] += 1
            fired = True

        return fired

    def build_hypothesis(self, random_frontier_merges: bool = False, allow_partial: bool = False) -> SuspensionAutomaton:
        """
        Builds the hypothesis from the structure of the tree. Can only be done if all basis nodes are input enabled and
        all frontier nodes are identified.

        :param bool random_frontier_merges: A bool to indicate if in the construction of the hypothesis, basis states may randomly selected
                                            from the candidate sets of the frontier states.
        :param bool allow_partial: If True, input transitions which are not yet enabled in a basis node are left out of the
                                   hypothesis instead of raising an AssertionError.
        :return SuspensionAutomaton: The hypothesis resulting from the tree as an suspension automaton.
        """
        tree_node_to_state: dict[LtsNode, LtsState] = dict()

        for node in self.basis:
            tree_node_to_state[node] = LtsState(f"s{node.id}")

        for basis_node, state in tree_node_to_state.items():
            for label in self.input_labels | basis_node.outputs():
                successor = basis_node.get_successor(label)

                if successor is None:
                    if allow_partial:
                        continue
                    raise AssertionError(f"Not all basis states are input-enabled: {label} is not enabled in {basis_node.id}")

                if successor not in self.basis:
                    candidate_set = self.find_candidates(successor)
                    if (not random_frontier_merges) and (len(candidate_set) != 1):
                        raise AssertionError(f"Frontier node {successor.id} is not identified with a unique basis node")

                    # A frontier node apart from all basis nodes has no state to go to until it is promoted.
                    if not candidate_set and allow_partial:
                        continue

                    successor = choice(list(candidate_set))

                state.transitions[label] = [tree_node_to_state[successor]]

        for node, state in tree_node_to_state.items():
            self.state_to_tree_node[state] = node

        return SuspensionAutomaton(tree_node_to_state[self.root], list(tree_node_to_state.values()))

    def prefix_to_frontier(self, trace: Trace) -> Trace:
        """
        Calculates the prefix of a trace until it has reached a frontier node.
        Returns the full trace if the trace does not reach the frontier.

        :param Trace trace: The trace to cut off until the frontier.
        :return Trace: The prefix until the frontier.
        """
        prefix = []
        current_node = self.root
        for label in trace:
            if current_node is None or current_node not in self.basis:
                break

            prefix.append(label)
            current_node = current_node.get_successor(label)

        return tuple(prefix)

    def conflict_processing_rule(self, hypothesis: SuspensionAutomaton) -> bool:
        """
        Resolves a conflict between the hypothesis and the tree by bringing the conflict closer to the frontier,
        such that the tree will never produce this hypothesis again.

        :param SuspensionAutomaton hypothesis: The produced hypothesis of the tree.
        :return bool: Indicates if a conflict has been resolved.
        """
        frontier = self.get_frontier()
        queue = deque(frontier)
        seen = set(frontier)

        while queue:
            r = queue.popleft()
            for child in r.successors.values():
                if child not in seen:
                    seen.add(child)
                    queue.append(child)

            if r in frontier:
                continue

            access_r = self.get_access_sequence(r)
            q = hypothesis.suspension_automaton_after(hypothesis.initial_state, access_r)

            if q is None:
                continue

            q_node = self.state_to_tree_node[q]

            sigma = r.get_witness(q_node)

            if sigma is None:
                continue

            prefix = self.prefix_to_frontier(access_r)
            suffix = access_r[len(prefix):]

            r_prime_access = prefix + suffix[:len(suffix) // 2]
            rho = access_r[len(r_prime_access):]


            q_prime_state = hypothesis.suspension_automaton_after(hypothesis.initial_state, r_prime_access)
            if q_prime_state is None:
                continue

            q_prime = self.state_to_tree_node[q_prime_state]
            self.do(q_prime, rho + sigma)
            self.statistics[CONFLICT_PROCESSING_NAME] += 1
            return True

        return False



    def __shortest_trace_difference(self, q_prime: LtsState, q: LtsState) -> Trace | None:
        """
        Checks if there exists a trace in the set (traces(q') - traces(q))

        :param LtsState q_prime: The state of which traces may include some traces which are not included in the traces of q.
        :param LtsState q: The state whose traces should include all traces of q'.
        :return Trace | None:   Either returns a trace in the symmetrical difference between traces(q) and traces(q'),
                                or no trace if there is no difference.
        """
        queue: deque[tuple[LtsState, LtsState, Trace]] = deque([(q_prime, q, ())])
        visited = {(q_prime, q)}

        while queue:
            p_prime, p, trace = queue.popleft()
            for label, targets in p_prime.transitions.items():
                if isinstance(label, Tau):
                    continue
                if label not in p.transitions:
                    return trace + (label,)
                pair = (targets[0], p.transitions[label][0])
                if pair not in visited:
                    visited.add(pair)
                    queue.append((*pair, trace + (label,)))

        return None

    def add_trace(self, node: LtsNode, trace: Trace):
        """
        Adds a new trace to the traces of 'node' in the tree without checking if the SUL supports it.

        :param LtsNode node: The node to add 'trace' to.
        """
        current_state = node
        for symbol in trace:
            current_state = current_state.extend_and_get(symbol)

    def quiescence_reducibility_rule(self, hypothesis: SuspensionAutomaton) -> bool:
        """
        Checks if the hypothesis satisfies the quiescence reducibility condition of a suspension automaton.
        I.e. checks if there are traces after a quiescence transition which are not in the traces of the state
        before the quiescence transition.

        :param SuspensionAutomaton hypothesis: The hypothesis that is checked if it satisfies the quiescence reducibility condition.
        :return bool: Indicates if the hypothesis violates the quiescence reducibility condition.
        """
        for q in hypothesis.states:
            if QUIESCENCE not in q.outputs():
                continue

            r = hypothesis.suspension_automaton_after(q, (QUIESCENCE,))

            if r is None:
                continue

            sigma = self.__shortest_trace_difference(r, q)

            if sigma is None:
                continue

            q_node = self.state_to_tree_node[q]
            q_prime = q_node.get_successor(QUIESCENCE)

            if q_prime is None:
                raise AssertionError(f"State {q} is quiescent in the hypothesis, but {q_node} does not allow a δ-transition in the tree.")

            if (self.do(q_prime, sigma)):
                self.add_trace(q_node, sigma)

            self.statistics[QUIESCENCE_REDUCIBILITY_NAME] += 1
            return True

        return False

    def equivalence_checking_rule(self, hypothesis: SuspensionAutomaton) -> bool:
        """
        Queries the oracle for a counter example on the current hypothesis.

        :param SuspensionAutomaton hypothesis: The current best guess of the trace equivalent suspension automaton of the sul.
        :return bool: Indicates if the oracle could find a counter example or not.
        """
        self.statistics[EQUIVALENCE_CHECKING_NAME] += 1
        counter_example: Trace = self.oracle.find_cex(hypothesis)

        if counter_example is None:
            return True

        counter_example_state = hypothesis.suspension_automaton_after(hypothesis.initial_state, counter_example)

        if counter_example_state:
            self.do(self.root, counter_example)
        else:
            self.insert_observation(counter_example)

        return False

    def reset_basis(self):
        """Resets the basis to only include the tree root."""
        self.basis = {self.root}
        self.root.reset_witness_list()

    def find_frontier_successors(self, node: LtsNode) -> set[LtsNode] | None:
        """
        Retrieves all possible successor frontier nodes via bfs. If the given node is not
        in the basis, none is returned.

        :param LtsNode node: The node of which the frontier nodes need to be know of.
        :return set[LtsNode] | None: all successor frontier states of the given node, or None if 
                                    node is not in the frontier.
        """
        if node not in self.basis:
            return None

        queue = deque([node])
        frontier_nodes = set()

        while queue:
            next_node = queue.popleft()

            if self.is_in_frontier(next_node):
                frontier_nodes |= {next_node}
                continue

            for label, successor in next_node.successors.items():
                if next_node.is_stable and label == QUIESCENCE:
                    continue
                queue.append(successor)

        return frontier_nodes

    def max_frontier_distance(self) -> int:
        frontier = self.get_frontier()
        distances = []
        for node in frontier:
            distances.append(node.nr_of_predecessors())

        return max(distances)


    def frontier_distance(self, node: LtsNode) -> int:
        """
        Calculates the distance between the node and the frontier. If the node is past the frontier, the
        positive distance to the frontier is returned. If the node is in the frontier, the distance is 0
        If the node is in the basis, the negated mean rounded up distance to all frontier nodes where the 
        node is heading is returned.

        :parameter LtsNode node: The node of which the distance to the frontier is calculated.
        :return int: The actual distance to the frontier, or the negative mean distance to the frontier if the
                    parameter node is in the basis. If no frontier state exists yet (i.e. the root at the moment of startup)
                    -inifity is returned
        """

        access_sequence = self.get_access_sequence(node)
        if node in self.basis:
            frontier_successors = self.find_frontier_successors(node)

            if not frontier_successors:
                return -maxsize - 1
            
            frontier_access_sequence_lengths = []
            for frontier_successor in frontier_successors:
                frontier_access_sequence_lengths.append(len(self.get_access_sequence(frontier_successor)))

            mean_distance_to_frontier = np.ceil(np.mean(frontier_access_sequence_lengths))

            return len(access_sequence) - mean_distance_to_frontier

        frontier_prefix = self.prefix_to_frontier(access_sequence)
        return len(access_sequence) - len(frontier_prefix)

    def access_sequences(self, nodes: set[LtsNode]) -> dict[LtsNode, Trace]:
        return {node: self.get_access_sequence(node) for node in nodes}
    

    def out(self, nodes: set[LtsNode]) -> set[Out]:
        result = set()

        for node in nodes:
            result |= node.outputs()

        return result

    def is_in_frontier(self, node: LtsNode) -> bool:
        if node in self.basis:
            return False

        return (node.parent in self.basis)

