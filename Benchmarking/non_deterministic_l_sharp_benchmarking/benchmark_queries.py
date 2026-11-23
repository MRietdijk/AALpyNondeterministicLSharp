from pathlib import Path
from time import perf_counter

from aalpy.automata.Lts import Lts, SuspensionAutomaton
from aalpy.learning_algs.non_deterministic.NonDeterministicLSharp import NonDeterministicLSharp
from aalpy.SULs import LtsAutomatonSUL
from aalpy.utils import load_automaton_from_file
from aalpy.utils.BenchmarkLtsModels import *

DOT_MODELS_DIR_LTS = Path(__file__).resolve().parents[2] / 'DotModels' / 'lts'


def print_statistics(statistics: dict[str, int | float]):
    labels = {name: name.replace('_', ' ').capitalize() for name in statistics}
    width = max(map(len, labels.values()), default=0)

    line = '-' * (width + 12)
    print(f'\n{line}')
    for name, value in statistics.items():
        print(f'{labels[name]:<{width}}  {value:>8}')
    print(line)


def run_benchmark(iots: Lts, show_learned_model: bool = False, show_original_model: bool = False,
                  show_tree: bool = False, show_stats: bool = True) -> SuspensionAutomaton:
    sul = LtsAutomatonSUL(iots)

    if show_original_model:
        iots.visualize("original_model")

    learn_algorithm = NonDeterministicLSharp(set(iots.get_input_alphabet()), sul, iots)

    start = perf_counter()
    hypothesis = learn_algorithm.run()
    end = perf_counter()

    if show_tree:
        learn_algorithm.observation_tree.save_dot('tree.dot')

    if show_learned_model:
        hypothesis.visualize()

    if show_stats:
        stats = learn_algorithm.get_statistics()
        stats['runtime_(seconds)'] = round(end - start, 4)
        print_statistics(stats)

    return hypothesis


BENCHMARK_MODELS = {
    'coffee_machine': coffee_machine,
    'non_deterministic_example': non_deterministic_example,
    'volpato_tretmans_1_iots': volpato_tretmans_1_iots,
    'volpato_tretmans_2_iots': volpato_tretmans_2_iots,
    'mqtt_broker': mqtt_broker,
    'unstable_sul': unstable_sul,
    'another_stable_example': another_stable_example,
    'tcp': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'TCP.dot', 'lts'),
    'le_3_center': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'LE-3Center.dot', 'lts'),
    'le_3_side': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'LE-3Side.dot', 'lts'),
}


if __name__ == '__main__':
    for name, build_model in BENCHMARK_MODELS.items():
        print(f'\n=== {name} ===')
        run_benchmark(build_model())
