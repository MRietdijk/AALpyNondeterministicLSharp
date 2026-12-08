import unittest

from aalpy.automata.Lts import Lts, In, Out, QUIESCENCE
from aalpy.SULs import LtsCompleteSUL


def coffee_machine():
    """After a coin, the machine non-deterministically serves coffee (back to s0) or tea (to quiescent s2)."""
    return Lts.from_state_setup({
        's0': {('?', 'coin'): ['s1']},
        's1': {('!', 'coffee'): ['s0'], ('!', 'tea'): ['s2']},
        's2': {('?', 'coin'): ['s1']},
    })


class LtsSULOutputQueryTests(unittest.TestCase):

    def test_complete_output_set(self):
        sul = LtsCompleteSUL(coffee_machine())
        self.assertIsNone(sul.query((In('coin'),), {Out('coffee'), Out('tea')}))
        self.assertIsNone(sul.query((), {QUIESCENCE}))

    def test_incomplete_output_set(self):
        sul = LtsCompleteSUL(coffee_machine())
        self.assertEqual(sul.query((In('coin'),), {Out('coffee')}), Out('tea'))
        self.assertEqual(sul.query((), set()), QUIESCENCE)

    def test_invalid_queries_raise(self):
        sul = LtsCompleteSUL(coffee_machine())
        with self.assertRaises(ValueError):
            sul.query((In('coin'), In('coin')), set())
        with self.assertRaises(ValueError):
            sul.query((In('coin'),), {Out('coffee'), Out('milk')})

    def test_query_resets_and_counts(self):
        sul = LtsCompleteSUL(coffee_machine())
        sul.query((In('coin'), Out('tea')), set())
        sul.query((), set())
        self.assertEqual(sul.num_queries, 2)
        self.assertEqual(sul.num_steps, 2)
        self.assertEqual(sul.current_states, {sul.lts.initial_state})

    def test_step_tracks_all_current_states(self):
        lts = coffee_machine()
        sul = LtsCompleteSUL(lts)
        sul.pre()
        sul.step(In('coin'))
        self.assertEqual(sul.current_states, {lts.get_state_by_id('s1')})
        self.assertEqual(lts.after_states(sul.current_states, (Out('tea'),)), {lts.get_state_by_id('s2')})


if __name__ == '__main__':
    unittest.main()
