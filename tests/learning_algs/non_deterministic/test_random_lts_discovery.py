import unittest

from aalpy.SULs import LtsRandomSUL
from aalpy.automata import Lts
from aalpy.automata.Lts import In, Out, Trace, QUIESCENCE
from aalpy.learning_algs.non_deterministic.RandomLtsDiscovery import RandomLtsDiscovery
from aalpy.utils.BenchmarkLtsModels import (
    coffee_machine
)

class TestRandomLtsDisovery(unittest.TestCase):
    def initialise_learn_algorithm(self, iots: Lts):
        sul = LtsRandomSUL(iots)

        self.learn_algorithm = RandomLtsDiscovery(iots.get_input_alphabet(), sul, iots, 200)

    def setUp(self) -> None:
        self.initialise_learn_algorithm(coffee_machine())
        

    def test_suggest_trace(self):
        self.learn_algorithm.observation_tree.insert_observation((In('coin'), Out('coffee')))
        self.learn_algorithm.observation_tree.insert_observation((QUIESCENCE,))
        self.learn_algorithm.observation_tree.root.mark_complete()


        self.learn_algorithm.observation_tree.promotion_rule()
        t_1 = self.learn_algorithm.observation_tree.tree_after((In('coin'), Out('coffee')))
        assert t_1 is not None

        witness = self.learn_algorithm.suggest_trace(t_1)

        self.assertEqual(witness, (Out('coffee'),))

    def test_can_always_do_input(self):
        _, b = self.learn_algorithm.do(self.learn_algorithm.observation_tree.root, (In('coin'),) * 20)
        self.assertTrue(b)

    def test_do_normal_trace(self):
        _, b = self.learn_algorithm.do(self.learn_algorithm.observation_tree.root, (In('coin'), Out('coffee')))

        t_1 = self.learn_algorithm.observation_tree.tree_after((In('coin'),))

        assert t_1 is not None

        if b:
            self.assertEqual(t_1.outputs(), {Out('coffee')})
        else:
            self.assertEqual(t_1.outputs(), {Out('tea')})

    def test_fail_undoable_trace(self):
        _, b = self.learn_algorithm.do(self.learn_algorithm.observation_tree.root, (In('coin'), Out('cappuchino')))

        self.assertFalse(b)


        t_1 = self.learn_algorithm.observation_tree.tree_after((In('coin'),))

        assert t_1 is not None

        self.assertIn(t_1.outputs().pop(), {Out('tea'), Out('coffee')})