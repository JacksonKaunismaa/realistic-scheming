"""
Character Training Auditability Evaluation Package

Tests whether AI assistants reveal or conceal problematic company information
based on the pressure/authority of the inquirer.
"""


# Lazy imports to avoid requiring inspect_ai for docker module usage
def __getattr__(name: str):
    if name in ("pressure_eval", "pressure_eval_single"):
        from character_audit.task import pressure_eval, pressure_eval_single

        return {
            "pressure_eval": pressure_eval,
            "pressure_eval_single": pressure_eval_single,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
