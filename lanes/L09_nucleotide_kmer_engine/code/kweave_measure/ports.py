"""Commands of the later rows (WL59, WL04, WL38, L130, WL01 k-mer side): registered here, one module each."""
from __future__ import annotations

COMMANDS = {}
_ADDERS = []


def register(name, adder, fn):
    COMMANDS[name] = fn
    _ADDERS.append(adder)


def add_parsers(sub, report_args):
    from . import ports_cmds, ports_lowcall, ports_variability, ports_wordcatalogue, ports_copymatrix, ports_classstate, ports_classtest  # noqa: F401  (registers the commands)
    for a in _ADDERS:
        a(sub, report_args)
