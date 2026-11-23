from pathlib import Path

from aalpy.automata.MealyMachine import MealyMachine
from aalpy.learning_algs.deterministic.LSharp import run_Lsharp
from aalpy.learning_algs.non_deterministic.NonDeterministicLSharp import NonDeterministicLSharp
from aalpy.oracles import PerfectKnowledgeEqOracle
from aalpy.SULs import LtsAutomatonSUL, MealySUL
from aalpy.utils import load_automaton_from_file, mealy_machine_to_lts

DOT_MODELS_DIR = Path(__file__).resolve().parents[2] / 'DotModels'


def print_result(title: str, result_non_deterministic: int | float, result_l_sharp: int | float):
    print(title)
    print(f"\tnon-deterministic L#: \t{result_non_deterministic}")
    print(f"\tclassic L#: \t\t{result_l_sharp}")
    print(f"\tratio: \t\t\t{result_non_deterministic / result_l_sharp:.2f}")


def benchmark_mealy_machine(mealy: MealyMachine):
    lts = mealy_machine_to_lts(mealy)
    lts_sul = LtsAutomatonSUL(lts)

    sul_mealy = MealySUL(mealy)
    eq_oracle = PerfectKnowledgeEqOracle(mealy.get_input_alphabet(), sul_mealy, mealy)

    non_deterministic_learn_alg = NonDeterministicLSharp(set(lts.get_input_alphabet()), lts_sul, lts)
    non_deterministic_learn_alg.run()
    l_sharp_results = run_Lsharp(mealy.get_input_alphabet(), sul_mealy, eq_oracle, 'mealy',
                                 return_data=True, print_level=0)
    assert isinstance(l_sharp_results, tuple)

    non_deterministic_l_sharp_results = non_deterministic_learn_alg.get_statistics()

    print("#" * 8)
    print_result("output queries:",
                 non_deterministic_l_sharp_results['output_query_calls'],
                 l_sharp_results[1]['queries_learning'])
    print("-" * 8)
    print_result("equivalence queries:",
                 non_deterministic_l_sharp_results['equivalence_query_calls'],
                 l_sharp_results[1]['queries_eq_oracle'])
    print("#" * 8)


BENCHMARK_MODELS = {
    'coffee_machine': DOT_MODELS_DIR / 'coffee_mealy.dot',
    'angluin_example': DOT_MODELS_DIR / 'Angluin_Mealy.dot',
    'bluetooth': DOT_MODELS_DIR / 'Bluetooth' / 'bluetooth_model.dot',
    'bluetooth_CYW43455': DOT_MODELS_DIR / 'Bluetooth' / 'CYW43455.dot',
}


if __name__ == '__main__':
    for name, path in BENCHMARK_MODELS.items():
        print(f'\n=== {name} ===')
        benchmark_mealy_machine(load_automaton_from_file(path, 'mealy'))
