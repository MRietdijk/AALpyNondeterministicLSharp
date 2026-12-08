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

        self.learn_algorithm = RandomLtsDiscovery(iots.get_input_alphabet(), sul, iots)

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

