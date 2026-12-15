from threading import Thread
from pathlib import Path
import numpy as np

from aalpy.learning_algs.non_deterministic.RandomLtsDiscovery import RandomLtsDiscovery
from aalpy.automata import Lts
from aalpy.SULs import LtsRandomSUL
from aalpy.utils import load_automaton_from_file, mealy_machine_to_lts
from aalpy.utils.BenchmarkLtsModels import *
from aalpy.learning_algs.non_deterministic.RandomLtsDiscovery import (
    RUN_TIME_NAME, 
    REQUIRED_RUNTIME, 
    MODEL_IS_LEARNED_NAME,
    DECISION_PROMOTION_NAME,
    REQUIRED_RESETS_NAME,
    REQUIRED_OUTPUTS_NAME,
    REQUIRED_NR_OF_TREE_STATES,
    REQUIRED_INPUTS_NAME,
    NR_OF_TREE_STATES_NAME,
    NR_OF_HYPOTHESIS_STATES_NAME,
    DECISION_RESET_NAME,
    DECISION_OUTPUT_NAME,
    DECISION_INPUT_NAME,
    BASIS_RESET_NAME,
    NR_OF_STEPS
)


DOT_MODELS_DIR = Path(__file__).resolve().parents[3] / 'DotModels'
DOT_MODELS_DIR_BLUETOOTH = DOT_MODELS_DIR / 'Bluetooth'
DOT_MODELS_DIR_LTS = DOT_MODELS_DIR / 'lts'


def print_statistics(title: str, statistics: dict[str, list[float]]) -> None:
    """Pretty-print the statistics dict as an aligned table."""

    def fmt(name, values):
        if name == RUN_TIME_NAME or name == REQUIRED_RUNTIME:
            return f"{np.mean(values):,.3f} s ± {np.std(values):,.2f}"
        if name == MODEL_IS_LEARNED_NAME:
            return f"{int(np.sum(values))} out of {len(values)} times"
        return f"{np.mean(values):,.2f} ± {np.std(values):,.2f}"

    rows = [(str(k), fmt(k, v)) for k, v in statistics.items()]
    key_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    width = key_w + val_w + 3

    with open('results.txt', 'a', encoding='utf-8') as f:    
        print(f"┌{'─' * (width + 2)}┐", file=f)
        print(f"│ {title.center(width)} │", file=f)
        print(f"├{'─' * (width + 2)}┤", file=f)
        for k, v in rows:
            print(f"│ {k.ljust(key_w)} : {v.rjust(val_w)} │", file=f)
        print(f"└{'─' * (width + 2)}┘", file=f)
        print("\n\n\n", file=f)

def run_benchmark(iots: Lts, runtime_s: int, visualize_process: bool = False, nr_of_experiments: int = 10) -> dict[str, list[float]]:
    overall_experiment_statistics = []

    for i in range(nr_of_experiments):
        iots.reset_to_initial()
        sul = LtsRandomSUL(iots)

        learning_algorithm = RandomLtsDiscovery(iots.get_input_alphabet(), sul, iots, 200)
        statistics = run_thread(learning_algorithm, visualize_process, runtime_s)
        overall_experiment_statistics.append(statistics)
        print(f"Done with experiment {i} in {statistics[RUN_TIME_NAME]} s, learned {statistics[NR_OF_HYPOTHESIS_STATES_NAME]} hypothesis states")

    return format_statistics(overall_experiment_statistics)

def format_statistics(statistics: list[dict[str, float]]):
    stat_lists = {
        DECISION_INPUT_NAME: [],
        DECISION_OUTPUT_NAME: [],
        DECISION_RESET_NAME: [],
        DECISION_PROMOTION_NAME: [],
        NR_OF_STEPS: [],
        NR_OF_TREE_STATES_NAME: [],
        NR_OF_HYPOTHESIS_STATES_NAME: [],
        RUN_TIME_NAME: [],
        BASIS_RESET_NAME: [],
        MODEL_IS_LEARNED_NAME: [],
        REQUIRED_OUTPUTS_NAME: [],
        REQUIRED_INPUTS_NAME: [],
        REQUIRED_RESETS_NAME: [],
        REQUIRED_NR_OF_TREE_STATES: [],
        REQUIRED_RUNTIME: [],
    }

    for statistic in statistics:
        for metric, value in statistic.items():
            stat_lists[metric].append(value)

    return stat_lists



def run_thread(learning_algorithm: RandomLtsDiscovery, visualize_process: bool = False, timeout: int = 180) -> dict[str, float]:
    thread = Thread(target=learning_algorithm.run, args=(visualize_process,))
    thread.start()
    thread.join(timeout=timeout)
    learning_algorithm.request_stop()
    thread.join()

    return learning_algorithm.get_statistics()


BENCHMARK_MODELS = {
    'coffee_machine': coffee_machine,
    'non_deterministic_example': non_deterministic_example,
    'volpato_tretmans_1_iots': volpato_tretmans_1_iots,
    'volpato_tretmans_2_iots': volpato_tretmans_2_iots,
    'mqtt_broker': mqtt_broker,
    'unstable_sul': unstable_sul,
    'another_stable_example': another_stable_example,
    'tcp': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'TCP.dot', 'lts'),
    # 'le_3_center': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'LE-3Center.dot', 'lts'),
    # 'le_3_side': lambda: load_automaton_from_file(DOT_MODELS_DIR_LTS / 'LE-3Side.dot', 'lts'),
    'CYW43455': lambda: mealy_machine_to_lts(load_automaton_from_file(DOT_MODELS_DIR_BLUETOOTH / 'CYW43455.dot', 'mealy'))
}

if __name__ == "__main__":
    for name, build_model in BENCHMARK_MODELS.items():
        nr_of_experiments = 5
        timeout = 5 * 60 # 5 minutes per run
        print(f"running IOTS: {name}")
        run_statistics = run_benchmark(build_model(), timeout, nr_of_experiments=nr_of_experiments)

        print_statistics(f"{name} mean over {nr_of_experiments} experiments with stdev", run_statistics)