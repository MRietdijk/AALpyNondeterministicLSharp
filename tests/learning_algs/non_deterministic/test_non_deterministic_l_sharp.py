import unittest

from aalpy.learning_algs.non_deterministic.LtsObservationTree import (
    PROMOTION_NAME,
    INPUT_EXTENSION_NAME,
    OUTPUT_EXTENSION_NAME,
    IDENTIFICATION_NAME,
    STABILITY_NAME,
    CONFLICT_PROCESSING_NAME,
    QUIESCENCE_REDUCIBILITY_NAME,
    EQUIVALENCE_CHECKING_NAME,
)
from aalpy.automata.Lts import Lts, SuspensionAutomaton, Trace
from aalpy.learning_algs.non_deterministic.NonDeterministicLSharp import NonDeterministicLSharp
from aalpy.SULs import LtsAutomatonSUL
from aalpy.oracles import PerfectKnowledgeLtsOracle
from aalpy.utils.BenchmarkLtsModels import (
    coffee_machine,
    mqtt_broker,
    volpato_tretmans_1_iots,
    volpato_tretmans_2_iots,
)


class TestRunNonDeterministicLSharp(unittest.TestCase):
    def learn_sul(self, iots : Lts, show_learned_model: bool = False, show_original_model: bool = False) -> SuspensionAutomaton:
        sul = LtsAutomatonSUL(iots)

        if show_original_model:
            iots.visualize()

        learn_algorithm = NonDeterministicLSharp(set(iots.get_input_alphabet()), sul, iots)

        hypothesis = learn_algorithm.run()

        if show_learned_model:
            hypothesis.visualize()

        return hypothesis

    def check_counter_example(self, iots: Lts, hypothesis: SuspensionAutomaton) -> (Trace | None):
        sul = LtsAutomatonSUL(iots)
        eq_oracle = PerfectKnowledgeLtsOracle(iots.get_input_alphabet(), sul, iots)
        return eq_oracle.find_cex(hypothesis)

    def test_learn_coffee_machine(self):
        coffee_machine_lts = coffee_machine()

        learned_sul = self.learn_sul(coffee_machine_lts)
        cex = self.check_counter_example(coffee_machine_lts, learned_sul)

        self.assertIsNone(cex)

    def test_statistics(self):
        coffee_machine_lts = coffee_machine()
        sul = LtsAutomatonSUL(coffee_machine_lts)

        learn_algorithm = NonDeterministicLSharp(set(coffee_machine_lts.get_input_alphabet()), sul, coffee_machine_lts)

        learn_algorithm.run()

        stats = learn_algorithm.observation_tree.get_current_stats()

        expected = {
            PROMOTION_NAME:                 1,
            INPUT_EXTENSION_NAME:           2,
            OUTPUT_EXTENSION_NAME:          2,
            IDENTIFICATION_NAME:            2,
            STABILITY_NAME:                 0,
            CONFLICT_PROCESSING_NAME:       0,
            QUIESCENCE_REDUCIBILITY_NAME:   0,
            EQUIVALENCE_CHECKING_NAME:      1,
            'equivalence_query_calls':      1,
            'nr_of_tree_states':            9,
            'nr_of_hypothesis_states':      2,
        }

        actual = {key: stats.get(key) for key in expected}
        self.assertEqual(actual, expected)

    def test_learn_mqtt(self):
        mqtt_lts = mqtt_broker()

        learned_sul = self.learn_sul(mqtt_lts)
        cex = self.check_counter_example(mqtt_lts, learned_sul)

        self.assertIsNone(cex)

    def test_learn_volpato_tretmans_2_iots(self):
        iots = volpato_tretmans_2_iots()

        learned_sul = self.learn_sul(iots)
        cex = self.check_counter_example(iots, learned_sul)

        self.assertIsNone(cex)

    def test_learn_volpato_tretmans_1_iots(self):
        iots = volpato_tretmans_1_iots()

        learned_sul = self.learn_sul(iots)
        cex = self.check_counter_example(iots, learned_sul)

        self.assertIsNone(cex)
