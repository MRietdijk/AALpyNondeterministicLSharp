import unittest
from itertools import combinations
from sys import maxsize

from aalpy.automata.Lts import Lts, In, Out, QUIESCENCE, Trace
from aalpy.SULs import LtsCompleteSUL
from aalpy.learning_algs.non_deterministic.LtsObservationTree import LtsObservationTree, LtsNode
from aalpy.oracles import PerfectKnowledgeLtsOracle

def coffee_machine():
    """After a coin, the machine non-deterministically serves coffee (back to s0) or tea (to quiescent s2)."""
    return Lts.from_state_setup({
        's0': {('?', 'coin'): ['s1']},
        's1': {('?', 'coin'): ['s1'], ('!', 'coffee'): ['s0'], ('!', 'tea'): ['s2']},
        's2': {('?', 'coin'): ['s1']},
    })

def coffee_or_tea_choice_machine():
    """After a coin, the machine non-deterministically serves coffee (to new state s2) or tea (to new state s3) afterwards, the observed output is only observed after throwing in coins"""
    return Lts.from_state_setup({
        's0': {('?', 'coin'): ['s1']},
        's1': {('?', 'coin'): ['s1'], ('!', 'coffee'): ['s2'], ('!', 'tea'): ['s3']},
        's2': {('?', 'coin'): ['s4']},
        's3': {('?', 'coin'): ['s5']},
        's4': {('!', 'coffee'): ['s2'], ('?', 'coin'): ['s4']},
        's5': {('!', 'tea'): ['s3'], ('?', 'coin'): ['s5']},
    })

def non_observable_non_deterministic_coffee_machine():
    """After a coin, the machine non-deterministically chooses to stop reacting (i.e. only quiescence to observe), or serves coffee or tea"""
    return Lts.from_state_setup({
        's0': {('?', 'coin'): ['s1', 's2']},
        's1': {('?', 'coin'): ['s1']},
        's2': {('?', 'coin'): ['s2'], ('!', 'coffee'): ['s0'], ('!', 'tea'): ['s0']}
    })

def unstable_sul():
    return Lts.from_state_setup({
        's0': {('?', 'a'): ['s3'], ('?', 'b'): ['s0'], ('τ', None): ['s2']},
        's1': {('?', 'a'): ['s1'], ('?', 'b'): ['s3']},
        's2': {('?', 'a'): ['s0'], ('?', 'b'): ['s1']},
        's3': {('?', 'a'): ['s1'], ('?', 'b'): ['s3'], ('!', 'x'): ['s1']},
    })

def unstable_quescent_reducible_coffee_sul():
    return Lts.from_state_setup({
        's0' : {('?', 'coin'): ['s1'], ('τ', None) : ['s2']},
        's1': {('!', 'tea'): ['s0'], ('?', 'coin'): ['s1']},
        's2': {('?', 'coin'): ['s3']},
        's3': {('!', 'coffee'): ['s0'], ('?', 'coin'):['s3']},
    })

def coffee_machine_deep_counter_example():
    return Lts.from_state_setup({
        's0' : {('?', 'coin'): ['s1']},
        's1': {('?', 'coin'): ['s1'], ('!', 'coffee'): ['s2']},
        's2': {('?', 'coin'): ['s3']},
        's3': {('?', 'coin'): ['s3'], ('!', 'coffee'): ['s4']},
        's4': {('?', 'coin'): ['s5']},
        's5': {('?', 'coin'): ['s5'], ('!', 'coffee'): ['s1'], ('!', 'tea'): ['s1']},
    })

class LtsObservationTreeTest(unittest.TestCase):
    
    def setUp(self) -> None:
        self.model: Lts = coffee_machine()
        self.sul = LtsCompleteSUL(self.model)
        self.oracle = PerfectKnowledgeLtsOracle(self.model.get_input_alphabet(), self.sul, self.model)
        self.ob_tree = LtsObservationTree(set(self.model.get_input_alphabet()), self.sul, self.oracle)
        self.root = self.ob_tree.root

    def test_getting_frontier(self):
        frontier = self.ob_tree.get_frontier()
        self.assertEqual(len(frontier), 0)

        self.ob_tree.insert_observation((In('coin'),))

        frontier = self.ob_tree.get_frontier()

        self.assertEqual(len(frontier), 1)

    def test_same_state_after_extending(self):
        q = self.root.extend_and_get(In('coin'))
        r = self.root.extend_and_get(In('coin'))

        self.assertIs(q, r)

    def test_quiescence_on_stable_node_is_a_self_loop(self):
        stable_node = self.root.extend_and_get(QUIESCENCE)
        same_node = stable_node.extend_and_get(QUIESCENCE)

        self.assertTrue(stable_node.is_stable)
        self.assertIs(stable_node, same_node)

    def test_quiescence_on_unstable_node_is_extension(self):
        unstable_node = self.root
        quiescence_successor = unstable_node.extend_and_get(QUIESCENCE)

        self.assertFalse(unstable_node.is_stable)
        self.assertIsNot(unstable_node, quiescence_successor)

    def test_correct_input_output_split(self):
        input_set = self.model.get_input_alphabet()
        output_set = self.model.get_output_alphabet()
        for label in input_set + output_set:
            self.root.extend_and_get(label)

        self.assertCountEqual(input_set, list(self.root.inputs()))
        self.assertCountEqual(output_set, list(self.root.outputs()))

    def test_no_witness_between_two_nodes_which_are_not_yet_apart(self):
        new_observation = (In('coin'), Out('coffee'))
        self.ob_tree.insert_observation(new_observation)

        q = self.ob_tree.tree_after(new_observation[:1])
        r = self.ob_tree.tree_after(new_observation)

        assert q is not None
        assert r is not None
        self.assertIsNone(q.get_witness(r))
        self.assertFalse(q.is_apart_from(r))


        self.assertIsNone(r.get_witness(q))
        self.assertFalse(r.is_apart_from(q))

    def test_trivial_witness_between_two_nodes_can_be_found(self):
        coffee_observation = (In('coin'), Out('coffee'))
        tea_observation = (In('coin'), Out('tea'))
        witnesses = [(Out('coffee'),), (Out('tea'),)]

        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation(coffee_observation)
        self.ob_tree.insert_observation(tea_observation)

        q = self.root
        r = self.ob_tree.tree_after((In('coin'),))

        assert q is not None
        assert r is not None

        q.mark_complete()

        self.assertIsNotNone(r.get_witness(q))
        self.assertIsNotNone(q.get_witness(r))
        self.assertTrue(r.is_apart_from(q))
        self.assertTrue(q.is_apart_from(r))

        self.assertIn(r.get_witness(q), witnesses)
        self.assertIn(q.get_witness(r), witnesses)

    def test_after_quiescence_state_is_complete_and_extended_with_stable_quiescence(self):
        self.ob_tree.insert_observation((QUIESCENCE,))

        q = self.ob_tree.tree_after((QUIESCENCE,))

        assert q is not None

        self.assertTrue(q.is_stable)
        self.assertTrue(q.is_complete)
        self.assertIs(q, self.ob_tree.tree_after((QUIESCENCE, QUIESCENCE)))

    def test_no_apartness_between_states_if_not_one_of_them_is_complete(self):
        coffee_observation = (In('coin'), Out('coffee'))
        tea_observation = (In('coin'), Out('coffee'))

        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation(coffee_observation)
        self.ob_tree.insert_observation(tea_observation)


        q = self.root
        r = self.ob_tree.tree_after((In('coin'),))

        assert q is not None
        assert r is not None

        self.assertIsNone(q.get_witness(r))
        self.assertIsNone(r.get_witness(q))
        self.assertFalse(q.is_apart_from(r))
        self.assertFalse(r.is_apart_from(q))

    def test_state_is_not_apart_from_itself(self):
        coffee_observation = (In('coin'), Out('coffee'))
        tea_observation = (In('coin'), Out('coffee'))

        self.ob_tree.insert_observation(coffee_observation)
        self.ob_tree.insert_observation(tea_observation)


        r = self.ob_tree.tree_after((In('coin'),))

        assert r is not None

        r.mark_complete()

        self.assertIsNone(r.get_witness(r))
        self.assertFalse(r.is_apart_from(r))

    def test_apartness_witness_is_further(self):
        # does not follow the actual SUL, but is a nice test for apartness
        many_coins_coffee_observation = (In('coin'),) + (Out('coffee'),) + (In('coin'),) * 8 + (Out('coffee'),)
        many_coins_tea_observation = (In('coin'),) + (Out('tea'),) + (In('coin'),) * 8 + (Out('tea'),)

        self.ob_tree.insert_observation(many_coins_coffee_observation)
        self.ob_tree.insert_observation(many_coins_tea_observation)

        q = self.ob_tree.tree_after(many_coins_coffee_observation[:2])
        r = self.ob_tree.tree_after(many_coins_tea_observation[:2])
        q_prime = self.ob_tree.tree_after(many_coins_coffee_observation[:-1])
        r_prime = self.ob_tree.tree_after(many_coins_tea_observation[:-1])



        assert q is not None
        assert r is not None
        assert q_prime is not None
        assert r_prime is not None

        q_prime.mark_complete()


        self.assertTrue(q.is_apart_from(r))
        self.assertTrue(r.is_apart_from(q))

        self.assertEqual(q.get_witness(r), many_coins_tea_observation[2:])
        self.assertEqual(r.get_witness(q), many_coins_tea_observation[2:])

        r_prime.mark_complete()

        witnesses = [many_coins_tea_observation[2:], many_coins_coffee_observation[2:]]

        self.assertIn(q.get_witness(r), witnesses)
        self.assertIn(r.get_witness(q), witnesses)

    def test_apartness_will_terminate_for_two_stable_states(self):
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation((In('coin'), QUIESCENCE))

        q = self.ob_tree.tree_after((QUIESCENCE,))
        r = self.ob_tree.tree_after((In('coin'), QUIESCENCE))

        assert q is not None
        assert r is not None

        self.assertFalse(q.is_apart_from(r))
        self.assertFalse(r.is_apart_from(q))

    def test_tree_after_not_observed(self):
        self.assertEqual(self.ob_tree.tree_after((QUIESCENCE,)), None)

    def test_get_access_sequence_for_just_observed_state(self):
        observation = (In('coin'),) * 8 + (Out('tea'),)
        observation_2 = (In('coin'),) * 7 + (Out('coffee'),)
        self.ob_tree.insert_observation(observation)
        self.ob_tree.insert_observation(observation_2)

        q = self.ob_tree.tree_after(observation)
        r = self.ob_tree.tree_after(observation_2)
        p = LtsNode()

        assert q is not None
        assert r is not None
        
        access_q = self.ob_tree.get_access_sequence(q)
        access_r = self.ob_tree.get_access_sequence(r)

        self.assertEqual(observation, access_q)
        self.assertEqual(observation_2, access_r)
        self.assertRaises(ValueError, self.ob_tree.get_access_sequence, p)


    def test_get_access_sequence_for_root(self):
        self.assertEqual(self.ob_tree.get_access_sequence(self.root), ())

    def test_stable_get_access_sequence(self):
        quiescence_trace: Trace = (QUIESCENCE,) * 8
        self.ob_tree.insert_observation(quiescence_trace)

        q = self.ob_tree.tree_after(quiescence_trace)

        assert q is not None

        access_q = self.ob_tree.get_access_sequence(q)

        self.assertEqual((QUIESCENCE,), access_q)

    def test_no_successor(self):
        self.ob_tree.insert_observation((In('coin'),))
        self.ob_tree.insert_observation((Out('coffee'),))
        
        self.assertIsNone(self.root.get_successor(QUIESCENCE))
        self.assertIsNotNone(self.root.get_successor(In('coin')))
        self.assertIsNotNone(self.root.get_successor(Out('coffee')))

    def test_find_candidates_and_identifier(self):
        self.ob_tree.insert_observation((Out(QUIESCENCE),))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))

        self.ob_tree.promotion_rule()
        self.ob_tree.output_extension_rule()

        self.ob_tree.insert_observation((In('coin'),) * 2 + (Out('coffee'),))
        self.ob_tree.insert_observation((In('coin'),) * 2 + (Out('tea'),))

        q = self.ob_tree.tree_after((In('coin'),))
        r = self.ob_tree.tree_after((In('coin'),) * 2)

        assert q is not None
        assert r is not None

        self.assertEqual(self.ob_tree.find_candidates(r), set([q]))
        self.assertEqual(self.ob_tree.find_identifier(r), q)

    def test_find_no_identifier_multiple_candidates(self):
        self.ob_tree.insert_observation((Out(QUIESCENCE),))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))

        self.ob_tree.promotion_rule()
        self.ob_tree.output_extension_rule()

        self.ob_tree.insert_observation((In('coin'),) * 2 + (Out('coffee'),))

        q = self.ob_tree.tree_after((In('coin'),))
        r = self.ob_tree.tree_after((In('coin'),) * 2)

        assert q is not None
        assert r is not None

        r.mark_complete()

        self.ob_tree.promotion_rule()

        self.assertEqual(self.ob_tree.basis, set([self.root, q, r]))

        self.ob_tree.insert_observation((In('coin'),) * 3 + (Out('coffee'),))

        p = self.ob_tree.tree_after((In('coin'),) * 3)

        assert p is not None

        self.assertEqual(self.ob_tree.find_candidates(p), set([q, r]))
        self.assertIsNone(self.ob_tree.find_identifier(p))

    def test_basis_state_identifies_itself(self):
        self.assertEqual(self.ob_tree.find_identifier(self.root), self.root)
        self.ob_tree.insert_observation((In('coin'),))
        self.assertEqual(self.ob_tree.find_candidates(self.root), set([self.root]))

    def test_find_no_identifier_no_candidates(self):
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.root.mark_complete()

        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        self.assertSetEqual(self.ob_tree.find_candidates(q), set())
        self.assertIsNone(self.ob_tree.find_identifier(q))


    def test_to_dot(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        coin_node = self.ob_tree.tree_after((In('coin'),))
        assert coin_node is not None
        self.root.mark_complete()

        tea_node = self.ob_tree.tree_after((In('coin'), Out('tea')))
        quiescent_node = self.ob_tree.tree_after((In('coin'), Out('tea'), QUIESCENCE))
        assert tea_node is not None and quiescent_node is not None

        coin_node.add_node_out_step()
        dot = self.ob_tree.to_dot(highlight={coin_node})

        root, coin, tea, quiescent = (f"t_{node.id}" for node in (self.root, coin_node, tea_node, quiescent_node))

        self.assertTrue(dot.startswith("digraph ObservationTree {"))
        self.assertIn(f'{root} [label="{root} ✓\\nout: 0", style="bold"];', dot)
        self.assertIn(f'{coin} [label="{coin}\\nout: 1", fillcolor="lightblue", style="dashed,filled"];', dot)
        self.assertIn(f'{tea} [label="{tea}\\nout: 0"];', dot)
        self.assertIn(f'{root} -> {coin} [label="?coin"];', dot)
        self.assertIn(f'{coin} -> {tea} [label="!tea"];', dot)
        self.assertIn(f'{tea} -> {quiescent} [label="!δ"];', dot)
        self.assertIn(f'{quiescent} [label="{quiescent} ✓\\nout: 0"];', dot)
        self.assertIn(f'{quiescent} -> {quiescent} [label="!δ"];', dot)

    def test_to_dot_max_depth_replaces_hidden_subtrees_by_placeholders(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        coin_node = self.ob_tree.tree_after((In('coin'),))
        tea_node = self.ob_tree.tree_after((In('coin'), Out('tea')))
        coffee_node = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        quiescent_node = self.ob_tree.tree_after((In('coin'), Out('tea'), QUIESCENCE))
        assert coin_node is not None and tea_node is not None and coffee_node is not None and quiescent_node is not None

        dot = self.ob_tree.to_dot(highlight={quiescent_node}, max_depth=1)

        coin = f"t_{coin_node.id}"
        self.assertIn(f'{coin} [label="{coin}\\nout: 0", style="dashed"];', dot)
        self.assertNotIn(f't_{tea_node.id} [', dot)
        self.assertNotIn(f't_{quiescent_node.id}', dot)
        # The tea subtree hides the tea node and its quiescent successor, and contains the highlighted node.
        self.assertIn(f'p_{tea_node.id} [label="… (2)", shape=box, color=grey, fontcolor=grey, style="dashed,filled", fillcolor="lightblue"];', dot)
        self.assertIn(f'p_{coffee_node.id} [label="… (1)", shape=box, color=grey, fontcolor=grey, style=dashed];', dot)
        self.assertIn(f'{coin} -> p_{tea_node.id} [label="!tea"];', dot)
        self.assertIn(f'{coin} -> p_{coffee_node.id} [label="!coffee"];', dot)

    def test_to_dot_focus_groups_hidden_children_in_one_placeholder(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('chocolate'), QUIESCENCE))
        coin_node = self.ob_tree.tree_after((In('coin'),))
        tea_node = self.ob_tree.tree_after((In('coin'), Out('tea')))
        coffee_node = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        chocolate_node = self.ob_tree.tree_after((In('coin'), Out('chocolate')))
        assert coin_node is not None and tea_node is not None and coffee_node is not None and chocolate_node is not None

        dot = self.ob_tree.to_dot(highlight={chocolate_node}, focus={coffee_node})

        coin, coffee = f"t_{coin_node.id}", f"t_{coffee_node.id}"
        # The focus node and its ancestors are drawn.
        self.assertIn(f't_{self.root.id} -> {coin} [label="?coin"];', dot)
        self.assertIn(f'{coin} -> {coffee} [label="!coffee"];', dot)
        # The tea and chocolate subtrees (2 nodes each) are grouped into one placeholder that hides the highlighted node.
        self.assertNotIn(f't_{tea_node.id}', dot)
        self.assertNotIn(f't_{chocolate_node.id}', dot)
        self.assertIn(f'h_{coin_node.id} [label="… (4)", shape=box, color=grey, fontcolor=grey, style="dashed,filled", fillcolor="lightblue"];', dot)
        self.assertIn(f'{coin} -> h_{coin_node.id} [label="+2", color=grey, fontcolor=grey, style=dashed];', dot)
        self.assertNotIn('p_', dot)

    def test_to_dot_without_max_depth_has_no_placeholders(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        self.assertNotIn('p_', self.ob_tree.to_dot())

    def test_nr_of_states_up_to_depth(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))

        self.assertEqual(self.ob_tree.get_nr_of_states(), 5)
        self.assertEqual(self.ob_tree.get_nr_of_states(0), 1)
        self.assertEqual(self.ob_tree.get_nr_of_states(1), 2)
        self.assertEqual(self.ob_tree.get_nr_of_states(2), 4)
        self.assertEqual(self.ob_tree.get_nr_of_states(10), 5)

    def test_frontier_depth(self):
        self.assertEqual(self.ob_tree.get_frontier_depth(), 0)
        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.assertEqual(self.ob_tree.get_frontier_depth(), 1)
        coin_node = self.ob_tree.tree_after((In('coin'),))
        assert coin_node is not None
        self.ob_tree.basis.add(coin_node)
        self.assertEqual(self.ob_tree.get_frontier_depth(), 2)

    def test_extension_enabled_and_not_enabled(self):
        self.ob_tree.insert_observation((QUIESCENCE,))

        self.assertTrue(self.root.is_enabled(QUIESCENCE))
        self.assertFalse(self.root.is_enabled(In('coin')))

    def test_witness_list(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE,))

        self.root.mark_complete()
        q_1 = self.ob_tree.tree_after((In('coin'),))
        assert q_1 is not None

        self.assertTrue(self.root.is_apart_from(q_1))

        self.assertIn(self.root.get_witness(q_1), self.root.witness_list[q_1])
        self.assertIn(self.root.get_witness(q_1), q_1.witness_list[self.root])

        self.ob_tree.reset_basis()

        self.assertEqual(self.root.witness_list, {})
        self.assertEqual(q_1.witness_list, {})
        self.assertEqual(self.ob_tree.basis, {self.root})

    def test_is_in_frontier(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.assertFalse(self.ob_tree.is_in_frontier(self.root))
        self.ob_tree.insert_observation((QUIESCENCE,))
        
        self.root.mark_complete()
        q_1 = self.ob_tree.tree_after((In('coin'),))
        assert q_1 is not None

        self.assertTrue(self.ob_tree.is_in_frontier(q_1))

        self.ob_tree.promotion_rule()

        self.assertFalse(self.ob_tree.is_in_frontier(q_1))

        q_2 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        q_3 = self.ob_tree.tree_after((QUIESCENCE,))

        assert q_2 is not None
        assert q_3 is not None

        self.assertTrue(self.ob_tree.is_in_frontier(q_2))
        self.assertTrue(self.ob_tree.is_in_frontier(q_3))

    def test_find_frontier_successors(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.ob_tree.insert_observation((QUIESCENCE,))

        self.root.mark_complete()

        self.ob_tree.promotion_rule()

        frontier_states = self.ob_tree.find_frontier_successors(self.root)

        q_1 = self.ob_tree.tree_after((QUIESCENCE,))
        q_2 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        q_3 = self.ob_tree.tree_after((In('coin'), Out('tea')))

        assert q_1 is not None
        assert q_2 is not None
        assert q_3 is not None

        self.assertEqual(frontier_states, set([q_1, q_2, q_3]))

    def test_find_frontier_successors_of_non_basis_state(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.ob_tree.insert_observation((QUIESCENCE,))

        self.root.mark_complete()

        self.ob_tree.promotion_rule()

        q_1 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        assert q_1 is not None

        frontier_states = self.ob_tree.find_frontier_successors(q_1)

        self.assertIsNone(frontier_states)

    def test_calculate_distance_from_frontier_of_basis_node(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))

        self.assertEqual(self.ob_tree.frontier_distance(self.root), -1)

    def test_calculate_distance_from_frontier_of_basis_node_with_multiple_frontier_states(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.ob_tree.insert_observation((QUIESCENCE,))

        self.root.mark_complete()

        self.ob_tree.promotion_rule()

        self.assertEqual(self.ob_tree.frontier_distance(self.root), -2)

    def test_calculate_distance_from_frontier_of_frontier_node(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))

        q_1 = self.ob_tree.tree_after((In('coin'),))
        assert q_1 is not None

        self.assertEqual(self.ob_tree.frontier_distance(q_1), 0) 

    def test_calculate_distance_from_frontier_of_node(self):
        self.ob_tree.insert_observation((In('bill'),))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))

        q_1 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        assert q_1 is not None

        self.assertEqual(self.ob_tree.frontier_distance(q_1), 1)

    def test_calculate_distance_from_frontier_where_frontier_does_not_exist(self):
        self.assertEqual(self.ob_tree.frontier_distance(self.root), -maxsize - 1)
        

                

class LtsObservationTreeOracleUsesTest(unittest.TestCase):
    def _init_with(self, model: Lts) -> None:
        self.model: Lts = model
        self.sul = LtsCompleteSUL(self.model)
        self.oracle = PerfectKnowledgeLtsOracle(self.model.get_input_alphabet(), self.sul, self.model)
        self.ob_tree = LtsObservationTree(set(self.model.get_input_alphabet()), self.sul, self.oracle)
        self.root = self.ob_tree.root

    def setUp(self) -> None:
        self._init_with(coffee_machine())

    def test_check_complete_output(self):
        b = self.ob_tree.output_extension(self.root)
        b_prime = self.ob_tree.output_extension(self.root)
        
        self.assertFalse(b)
        self.assertTrue(b_prime)

        self.assertIsNotNone(self.ob_tree.tree_after((QUIESCENCE,)))
        self.assertTrue(self.root.is_enabled)

    def test_check_complete_output_after_coin(self):
        self.ob_tree.insert_observation((In('coin'), Out('tea')))

        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        b = self.ob_tree.output_extension(q)
        b_prime = self.ob_tree.output_extension(q)

        self.assertFalse(b)
        self.assertTrue(b_prime)
        self.assertCountEqual(q.outputs(), set([Out('tea'), Out('coffee')]))


    def test_assertion_all_observations_in_tree_are_from_sul(self):
        self.ob_tree.insert_observation((In('coin'), Out('cappuchino')))

        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        self.assertRaises(ValueError, self.ob_tree.output_extension, q)

    def test_do_empty_trace(self):
        self.assertTrue(self.ob_tree.do(self.root, []))

    def test_do_new_trace_in_tree(self):
        trace = (In('coin'), Out('coffee'))
        b = self.ob_tree.do(self.root, trace)
        q = self.ob_tree.tree_after(trace)

        self.assertTrue(b)
        self.assertIsNotNone(q)


    def test_do_new_trace_not_in_tree(self):
        trace = (In('coin'), Out('tea'), Out('coffee'))

        b = self.ob_tree.do(self.root, trace)
        q = self.ob_tree.tree_after(trace[:1])
        r = self.ob_tree.tree_after(trace[:2])

        assert q is not None
        assert r is not None

        self.assertFalse(b)
        self.assertIn(Out('tea'), q.outputs())
        self.assertTrue(r.is_complete)

    def test_do_quiescent_trace(self):
        trace: Trace = (QUIESCENCE,) * 8

        b = self.ob_tree.do(self.root, trace)

        q = self.ob_tree.tree_after(trace[:1])

        assert q is not None

        self.assertTrue(b)
        self.assertTrue(q.is_complete)

    def test_do_non_observable_non_determinism(self):
        self._init_with(non_observable_non_deterministic_coffee_machine())

        trace: Trace = (In('coin'),)

        self.ob_tree.insert_observation(trace)

        q_1 = self.ob_tree.tree_after(trace)

        assert q_1 is not None

        b = self.ob_tree.do(q_1, (Out('cappuchino'),))

        self.assertFalse(b)
        self.assertEqual(q_1.outputs(), set([Out('coffee'), Out('tea'), QUIESCENCE]))
        self.assertTrue(q_1.is_complete)


class LtsObservationTreeBuildingRules(unittest.TestCase):
    def _init_with(self, model: Lts) -> None:
        self.model: Lts = model
        self.sul = LtsCompleteSUL(self.model)
        self.oracle = PerfectKnowledgeLtsOracle(self.model.get_input_alphabet(), self.sul, self.model)
        self.ob_tree = LtsObservationTree(set(self.model.get_input_alphabet()), self.sul, self.oracle)
        self.root = self.ob_tree.root
        
    def setUp(self) -> None:
        self._init_with(coffee_machine())

    def test_extension_rule(self):
        b = self.ob_tree.input_extension_rule()
        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        self.assertTrue(b)

        self.assertTrue(len(q.outputs()) > 0)

        b_prime = self.ob_tree.input_extension_rule()

        self.assertFalse(b_prime)

    def test_promotion_rule(self):
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        
        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        self.assertEqual(self.ob_tree.basis, set([self.root]))

        self.ob_tree.promotion_rule()

        self.assertEqual(self.ob_tree.basis, set([self.root, q]))

    def test_completion_rule(self):
        self.test_promotion_rule()

        self.ob_tree.output_extension_rule()

        q = self.ob_tree.tree_after((In('coin'),))

        assert q is not None

        self.assertTrue(q.is_complete)
        self.assertEqual(q.outputs(), set([Out('coffee'), Out('tea')]))

    def test_identification_rule_completing_a_node(self):
        self.test_promotion_rule()

        self.ob_tree.insert_observation((In('coin'), In('coin')))

        b = self.ob_tree.identification_rule()

        self.assertTrue(b)
        q_0 = self.root
        q_1 = self.ob_tree.tree_after((QUIESCENCE,))
        q_2 = self.ob_tree.tree_after((In('coin'),))
        q_3 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        q_4 = self.ob_tree.tree_after((In('coin'),) * 2)

        assert q_1 is not None
        assert q_2 is not None
        assert q_3 is not None
        assert q_4 is not None

        self.assertEqual(self.ob_tree.find_identifier(q_4), q_2)
        self.assertEqual(self.ob_tree.find_identifier(q_3), q_0)
        self.assertEqual(self.ob_tree.find_identifier(q_1), q_0)

        self.assertLessEqual(q_4.outputs(), set([Out('coffee'), Out('tea')]))
        self.assertEqual(q_3.outputs(), set([QUIESCENCE]))

    def test_identifying_a_quiescent_state_which_has_outputs_enabled(self):
        self._init_with(non_observable_non_deterministic_coffee_machine())

        quiescent_trace = (In('coin'), QUIESCENCE)
        tea_trace = (In('coin'), Out('tea'))
        coffee_trace = (In('coin'), Out('coffee'))
        
        
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation(quiescent_trace)
        self.ob_tree.insert_observation(tea_trace)
        self.ob_tree.insert_observation(coffee_trace)

        q_0 = self.root
        q_1 = self.ob_tree.tree_after((In('coin'),))
        q_2 = self.ob_tree.tree_after(quiescent_trace)
        q_3 = self.ob_tree.tree_after(tea_trace)
        q_4 = self.ob_tree.tree_after(coffee_trace)

        assert q_1 is not None
        assert q_2 is not None
        assert q_3 is not None
        assert q_4 is not None

        self.ob_tree.output_extension_rule()
        self.ob_tree.promotion_rule()

        self.assertIn(q_1, self.ob_tree.basis)

        self.ob_tree.identification_rule()

        self.assertEqual(q_2.outputs(), set([QUIESCENCE]))
        self.assertEqual(q_3.outputs(), set([QUIESCENCE]))
        self.assertEqual(q_4.outputs(), set([QUIESCENCE]))


    def test_identification_rule_not_completing_a_node(self):
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'),) * 2)

        q_0 = self.root
        q_2 = self.ob_tree.tree_after((In('coin'),))
        q_3 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        q_4 = self.ob_tree.tree_after((In('coin'), Out('tea')))
        q_5 = self.ob_tree.tree_after((In('coin'),) * 2)

        assert q_2 is not None
        assert q_3 is not None
        assert q_4 is not None
        assert q_5 is not None
        
        q_2.mark_complete()
        self.ob_tree.promotion_rule()
        self.ob_tree.identification_rule()

        self.assertLessEqual(q_5.outputs(), set([Out('coffee'), Out('tea')]))
        self.assertEqual(self.ob_tree.find_identifier(q_5), q_2)
        self.assertEqual(q_3.outputs(), set([QUIESCENCE]))
        self.assertEqual(q_4.outputs(), set([QUIESCENCE]))
        self.assertEqual(self.ob_tree.find_identifier(q_3), q_0)
        self.assertEqual(self.ob_tree.find_identifier(q_4), q_0)

    def test_stability_rule(self):
        self._init_with(unstable_sul())

        a_b_q_trace = (In('a'), In('b'), QUIESCENCE)
        b_q_a_q_trace = (In('b'), QUIESCENCE, In('a'), QUIESCENCE)
        b_a_x_trace = (In('b'), In('a'), Out('x'))
        b_a_q_trace = (In('b'), In('a'), QUIESCENCE)
        
        self.ob_tree.insert_observation(a_b_q_trace)
        self.ob_tree.insert_observation(b_q_a_q_trace)
        self.ob_tree.insert_observation(b_a_x_trace)
        self.ob_tree.insert_observation(b_a_q_trace)

        q_a = self.ob_tree.tree_after((In('a'),))
        q_ab = self.ob_tree.tree_after((In('a'), In('b')))
        r = self.ob_tree.tree_after(a_b_q_trace)
        q_b = self.ob_tree.tree_after((In('b'),))
        r_prime = self.ob_tree.tree_after((In('b'), QUIESCENCE))
        r_prime_a = self.ob_tree.tree_after((In('b'), QUIESCENCE, In('a')))

        assert q_a is not None
        assert q_ab is not None
        assert r is not None
        assert q_b is not None
        assert r_prime is not None
        assert r_prime_a is not None

        self.ob_tree.insert_observation((QUIESCENCE, In('b'), QUIESCENCE))
        self.ob_tree.insert_observation((In('a'), Out('x')))
        self.ob_tree.insert_observation((In('a'), QUIESCENCE, In('b'), QUIESCENCE))
        self.ob_tree.insert_observation((In('a'), In('b'), Out('x')))
        self.ob_tree.insert_observation(a_b_q_trace + (In('b'), Out('x')))
        self.ob_tree.insert_observation((In('b'), QUIESCENCE, In('b'), Out('x')))

        q_0_q_b = self.ob_tree.tree_after((QUIESCENCE, In('b')))
        q_a_q_b = self.ob_tree.tree_after((In('a'), QUIESCENCE, In('b')))

        assert q_0_q_b is not None
        assert q_a_q_b is not None

        for node in [self.root, q_a, q_b, q_ab, r_prime_a, q_0_q_b, q_a_q_b]:
            node.mark_complete()

        self.ob_tree.basis = self.ob_tree.basis | {q_b, q_ab, q_a}

        for p, p_prime in combinations(self.ob_tree.basis, 2):
            self.assertTrue(p.is_apart_from(p_prime))

        self.assertEqual(self.ob_tree.find_identifier(r), q_b)
        self.assertEqual(q_b.get_witness(r_prime), (In('a'), Out('x')))

        self.assertTrue(self.ob_tree.stablility_rule())

        r_a = self.ob_tree.tree_after(a_b_q_trace + (In('a'),))

        assert r_a is not None

        self.assertTrue(r_a.is_complete)
        self.assertEqual(r_a.outputs(), set([QUIESCENCE]))
        self.assertTrue(r.is_apart_from(q_b))
        self.assertIsNone(self.ob_tree.find_identifier(r))

        self.ob_tree.promotion_rule()

        self.assertTrue(r in self.ob_tree.basis or r_prime in self.ob_tree.basis)
        self.assertFalse(r in self.ob_tree.basis and r_prime in self.ob_tree.basis)

class LtsObservationTreeHypothesisRules(unittest.TestCase):
    def _init_with(self, model: Lts) -> None:
            self.model: Lts = model
            self.sul = LtsCompleteSUL(self.model)
            self.oracle = PerfectKnowledgeLtsOracle(self.model.get_input_alphabet(), self.sul, self.model)
            self.ob_tree = LtsObservationTree(set(self.model.get_input_alphabet()), self.sul, self.oracle)
            self.root = self.ob_tree.root

    def _build_normal_coffee_machine_tree(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee'), QUIESCENCE))
        q_2 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        assert q_2 is not None
        q_2.mark_complete()
        self.ob_tree.insert_observation((In('coin'), In('coin'), Out('coffee')))
        self.ob_tree.promotion_rule()
        self.assertTrue(len(self.ob_tree.basis) == 2)

    def _build_full_coffee_tea_machine(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee'), QUIESCENCE))
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))
        q_2 = self.ob_tree.tree_after((In('coin'),))
        assert q_2 is not None
        q_2.mark_complete()
        self.ob_tree.insert_observation((In('coin'), In('coin'), Out('coffee')))
        self.ob_tree.promotion_rule()
        self.assertTrue(len(self.ob_tree.basis) == 2)
        


    def setUp(self) -> None:
        self._init_with(coffee_machine())


    def test_equivalence_rule(self):
        self._build_normal_coffee_machine_tree()

        self.ob_tree.equivalence_checking_rule(self.ob_tree.build_hypothesis())

        q_8 = self.ob_tree.tree_after((In('coin'), Out('tea')))

        assert q_8 is not None

    def test_equivalence_rule_without_counter_example(self):
        self._build_full_coffee_tea_machine()
        b = self.ob_tree.equivalence_checking_rule(self.ob_tree.build_hypothesis())
        self.assertTrue(b)

    def test_quiescence_reducible_rule(self):
        self._init_with(unstable_quescent_reducible_coffee_sul())
        self.ob_tree.insert_observation((QUIESCENCE, In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE, In('coin'), Out('coffee'), In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE, In('coin'), In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE, In('coin'), Out('coffee'), QUIESCENCE))
        self.ob_tree.insert_observation((QUIESCENCE, In('coin'), Out('coffee'), In('coin'), Out('tea')))

        self.ob_tree.insert_observation((In('coin'), Out('tea')))
        self.ob_tree.insert_observation((In('coin'), Out('tea'), In('coin'), Out('tea')))
        self.ob_tree.insert_observation((In('coin'), In('coin'), Out('tea')))
        self.ob_tree.insert_observation((In('coin'), Out('tea'), QUIESCENCE))

        complete_traces = [
            [],
            (QUIESCENCE,),
            (QUIESCENCE, In('coin')),
            (QUIESCENCE, In('coin'), In('coin')),
            (QUIESCENCE, In('coin'), Out('coffee')),
            (In('coin'), Out('tea')),
        ]
        for trace in complete_traces:
            node = self.ob_tree.tree_after(trace)
            assert node is not None
            node.mark_complete()

        self.ob_tree.promotion_rule()
        self.ob_tree.promotion_rule()
        self.assertEqual(len(self.ob_tree.basis), 4)

        self.assertIsNone(self.ob_tree.tree_after((In('coin'), Out('coffee'))))

        b = self.ob_tree.quiescence_reducibility_rule(self.ob_tree.build_hypothesis())

        self.assertTrue(b)
        self.assertIsNotNone(self.ob_tree.tree_after((In('coin'), Out('coffee'))))

    def test_conflict_processing_rule(self):
        self._init_with(coffee_machine_deep_counter_example())
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.promotion_rule()
        self.ob_tree.input_extension_rule()
        self.ob_tree.output_extension_rule()
        self.ob_tree.identification_rule()

        self.ob_tree.insert_observation((In('coin'), Out('coffee'), In('coin'), Out('coffee'), In('coin'), In('coin'), Out('tea')))
        self.ob_tree.identification_rule()
        self.ob_tree.conflict_processing_rule(self.ob_tree.build_hypothesis())

        q_8 = self.ob_tree.tree_after((In('coin'), In('coin')))
        assert q_8 is not None

        self.assertTrue(q_8.is_complete)
        


    


class LtsObservationTreeBuildHypothesis(unittest.TestCase):
    def setUp(self) -> None:
        self.model: Lts = coffee_machine()
        self.sul = LtsCompleteSUL(self.model)
        self.oracle = PerfectKnowledgeLtsOracle(self.model.get_input_alphabet(), self.sul, self.model)
        self.ob_tree = LtsObservationTree(set(self.model.get_input_alphabet()), self.sul, self.oracle)
        self.root = self.ob_tree.root

    def test_assumption_all_states_are_input_enabled(self):
        self.assertRaisesRegex(AssertionError, r"Not all basis states are input-enabled: .+ is not enabled in .+", self.ob_tree.build_hypothesis)

    def test_partial_hypothesis_leaves_out_missing_inputs(self):
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()

        self.assertRaises(AssertionError, self.ob_tree.build_hypothesis)

        hypothesis = self.ob_tree.build_hypothesis(allow_partial=True)
        self.assertEqual(len(hypothesis.states), 1)
        self.assertIn(QUIESCENCE, hypothesis.initial_state.transitions)
        self.assertNotIn(In('coin'), hypothesis.initial_state.transitions)

    def test_assumption_all_frontier_states_are_identifier(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((In('coin'), In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.promotion_rule()

        self.assertTrue(len(self.ob_tree.basis) == 2)

        self.assertRaisesRegex(AssertionError, r"Frontier node .+ is not identified with a unique basis node", self.ob_tree.build_hypothesis)

    def test_build_normal_coffee_machine_hypothesis(self):
        self.ob_tree.insert_observation((In('coin'), Out('coffee')))
        self.ob_tree.insert_observation((QUIESCENCE,))
        self.root.mark_complete()
        self.ob_tree.insert_observation((In('coin'), Out('coffee'), QUIESCENCE))
        q_2 = self.ob_tree.tree_after((In('coin'), Out('coffee')))
        assert q_2 is not None
        q_2.mark_complete()
        self.ob_tree.insert_observation((In('coin'), In('coin'), Out('coffee')))

        self.ob_tree.promotion_rule()

        self.assertTrue(len(self.ob_tree.basis) == 2)

        h = self.ob_tree.build_hypothesis()

        self.assertTrue(len(h.states) == 2)

        q = h.suspension_automaton_after(h.initial_state, (QUIESCENCE,))
        self.assertEqual(h.initial_state, q)

        r = h.suspension_automaton_after(h.initial_state, (In('coin'),))
        assert r is not None

        self.assertEqual(h.initial_state, h.suspension_automaton_after(h.initial_state, (In('coin'), Out('coffee'))))

 



if __name__ == '__main__':
    unittest.main()

