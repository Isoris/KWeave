"""Run record and provenance header of every kweave_measure output (PORT_RULES rule 5): tool and dependency versions,
command line, parameters, seeds, input md5. The identity-guard mark is not adopted by KWeave (no such mark in nkmer)."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd

from . import MEASURE_VERSION, drawcheck

STRICT = 1 - 1e-6                                        # for a test that needs P < alpha: a P equal to alpha does not pass


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Run:
    def __init__(self, command, out, inputs: dict, params: dict, maturity: str, argv=None):
        self.command, self.out, self.maturity = command, out, maturity
        os.makedirs(out, exist_ok=True)
        self.inputs = {k: (os.path.basename(v), md5(v)) for k, v in inputs.items() if v and os.path.isfile(v)}
        self.params = params
        self.argv = list(argv if argv is not None else sys.argv[1:])
        self.extra = []
        self.written = []

    def warn_draws(self, draws, tests, distinct=None, **kw):
        """drawcheck.warn: printed to standard error, and a line in the header of every table written after it. -> its text"""
        t = drawcheck.warn(draws, tests, distinct=min(distinct, 10 ** 18) if distinct else None, **kw)
        if t:
            self.extra.append("# " + t)
        return t

    def header(self):
        lines = [f"# kweave_measure {MEASURE_VERSION} command {self.command} {self.maturity}",
                 f"# date {datetime.date.today().isoformat()}; python {platform.python_version()}; numpy {np.__version__}; pandas {pd.__version__}",
                 "# inputs: " + ("; ".join(f"{k}={b} md5 {m}" for k, (b, m) in self.inputs.items()) or "none"),
                 "# parameters: " + json.dumps(self.params, sort_keys=True, default=str)]
        return lines + self.extra

    def write(self, df: pd.DataFrame, name, extra=()):
        p = os.path.join(self.out, name)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            for line in self.header() + list(extra):
                fh.write(line.rstrip("\n") + "\n")
            df.to_csv(fh, sep="\t", index=False)
        self.written.append(name)
        return p

    def close(self):
        rec = dict(tool="kweave_measure", version=MEASURE_VERSION, command=self.command, maturity=self.maturity,
                   argv=self.argv, inputs={k: dict(file=b, md5=m) for k, (b, m) in self.inputs.items()}, parameters=self.params,
                   outputs=self.written, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                   date=datetime.datetime.now().isoformat(timespec="seconds"), header_extra=self.extra)
        with open(os.path.join(self.out, f"RUN_RECORD_{self.command}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, default=str)
