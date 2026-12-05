"""Anode-free Li-metal cell with a gel electrolyte: a P2D model written from scratch."""
from .params import Params, ocp_nmc811, F, R
from .model import Cell, run_cc, make_grid, Result

__all__ = ["Params", "ocp_nmc811", "F", "R", "Cell", "run_cc", "make_grid", "Result"]
