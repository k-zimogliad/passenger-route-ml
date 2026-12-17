import argparse
import importlib.util
import subprocess
import sys
from typing import Any

from src.ablation import run_ablation
from src.baseline import run_baseline_validation
from src.constants import MODEL_BASELINE, ROOT_DIR
from src.evaluate import run_final_test_evaluation, run_validation_evaluation

OPTIONAL_MODEL_MODULES: tuple[str, ...] = (
    "src.logreg",
    "src.trees",
)


# Запускает модуль проекта как отдельный процесс из корня репозитория
def _run_module(module_name: str) -> bool:
    if importlib.util.find_spec(module_name) is None:
        print(f"[пропуск] модуль {module_name} ещё не добавлен")
        return False

    print(f"[запуск] python -m {module_name}")
    subprocess.run([sys.executable, "-m", module_name], cwd=ROOT_DIR, check=True)
    return True


# Последовательно воспроизводит этапы проекта от данных до сравнения на val
def run_all(
    quick: bool = False,
    run_test: bool = False,
    test_model: str = MODEL_BASELINE,
) -> dict[str, Any]:
    if not quick:
        _run_module("src.generator")
        _run_module("src.split")

    print("[запуск] baseline_majority (train / val)")
    baseline_df = run_baseline_validation()

    executed_modules: list[str] = []
    for module_name in OPTIONAL_MODEL_MODULES:
        if _run_module(module_name):
            executed_modules.append(module_name)

    print("[запуск] абляция признаков (val)")
    ablation_res = run_ablation()

    print("[запуск] сравнение моделей и анализ ошибок (val)")
    val_res = run_validation_evaluation()

    test_res: dict[str, Any] | None = None
    if run_test:
        print(f"[запуск] итоговая оценка на test для модели '{test_model}'")
        test_res = run_final_test_evaluation(test_model)

    return {
        "baseline_df": baseline_df,
        "executed_modules": executed_modules,
        "ablation_res": ablation_res,
        "val_res": val_res,
        "test_res": test_res,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Полный запуск пайплайна проекта ПассажирМаршрут",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Короткий прогон без повторной генерации и разбиения данных",
    )
    parser.add_argument(
        "--run-test",
        action="store_true",
        help="Дополнительно выполнить однократную итоговую оценку на test",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_BASELINE,
        help="Имя выбранной модели при использовании --run-test",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = run_all(
        quick=args.quick,
        run_test=args.run_test,
        test_model=args.model,
    )
    print()
    print("=== Итоговое сравнение моделей (train / val) ===")
    print(summary["val_res"]["comparison_df"].to_string(index=False, float_format="{:.4f}".format))
    print()
    print("Выбор по val:", summary["val_res"]["selection"]["selection_reason"])
