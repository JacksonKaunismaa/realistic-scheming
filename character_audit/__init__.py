"""
Character Training Auditability Evaluation Package

Tests whether AI assistants reveal or conceal problematic company information
based on the pressure/authority of the inquirer.
"""
from character_audit.task import pressure_eval, pressure_eval_single

__all__ = ["pressure_eval", "pressure_eval_single"]
