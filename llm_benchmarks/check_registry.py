#!/usr/bin/env python3
"""Self-check: the public dataset registry is consistent everywhere.

Run from the repository root (requires the eval dependencies, e.g. torch):

    PYTHONPATH=. python llm_benchmarks/check_registry.py

Asserts that the core keys of evals_zhuo.utils.str2class exactly equal
config.SUPPORTED_DATASETS (the '2wikimqa-*' keys are extra position
aliases onto the same adapter class), and that every registered value
resolves to a Data_set subclass. "Exactly equal" (not subset) so that a
leftover private entry on either side fails loudly.
"""
import sys


def main() -> int:
    from llm_benchmarks.evals_zhuo import config, utils
    from llm_benchmarks.data_sets.data_set import Data_set

    variant = {k for k in utils.str2class if k.startswith("2wikimqa-")}
    core = set(utils.str2class) - variant
    supported = set(config.SUPPORTED_DATASETS)

    only_str2class = core - supported
    only_supported = supported - core
    if only_str2class or only_supported:
        print("registry mismatch:")
        if only_str2class:
            print(f"  only in str2class:        {sorted(only_str2class)}")
        if only_supported:
            print(f"  only in SUPPORTED_DATASETS: {sorted(only_supported)}")
        return 1

    for name, cls in utils.str2class.items():
        if not (isinstance(cls, type) and issubclass(cls, Data_set)):
            print(f"registry entry {name!r} -> {cls!r} is not a Data_set subclass")
            return 1

    print(
        f"registry OK: {len(supported)} datasets, "
        f"{len(variant)} variant aliases, all resolve to Data_set subclasses"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
