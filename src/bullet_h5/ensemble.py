"""Sensitivity suite, 5-fold strong-lensing cross-validation, and 80 Poisson bootstrap fits."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .joint import Fit, JointInputs, load_joint_inputs
from .utils import ProjectPaths, beta


def run_ensemble(paths: ProjectPaths, inputs: JointInputs | None = None, n_boots: int = 80) -> None:
    inputs = inputs or load_joint_inputs(paths)
    rng = np.random.default_rng(4598)
    model = Fit(inputs)
    p = model.solve()

    logs: list[str] = []

    def log(*parts: object) -> None:
        line = " ".join(str(x) for x in parts)
        logs.append(line)
        print(line, flush=True)

    log("baseline", model.B @ p, model.target, model.diagnostics(p))
    pp = [p]
    names = ["baseline"]
    c = inputs.cat.table
    idx = inputs.idx
    scenarios = [
        ("no_boundary", dict(err=1e6)),
        ("low_outer", dict(bound=0.7)),
        ("high_outer", dict(bound=1.3)),
        ("soft_outer", dict(err=0.025)),
        ("loose_outer", dict(err=0.05)),
        ("reg1", dict(reg=1)),
        ("reg4", dict(reg=4)),
        ("response80", dict(response=0.8)),
        ("response120", dict(response=1.2)),
        ("noSL", dict(sw=0)),
        ("zmedian", dict(beta_w=beta(np.where(c["Z_SPEC"][idx] > 0, inputs.zs, np.maximum(0.31, c["Z500"][idx]))))),
        ("core_included", dict(weight=(cKDTree(np.c_[inputs.sx, inputs.sy]).query(np.c_[inputs.wx, inputs.wy])[0] > 2))),
    ]
    for name, kwargs in scenarios:
        p1 = model.solve(**kwargs)
        names.append(name)
        pp.append(p1)
        log(name, model.B @ p1, model.diagnostics(p1))

    fam, ii = np.unique(inputs.families, return_inverse=True)
    test = np.zeros_like(model.t)
    for k in range(5):
        keep = ii % 5 != k
        pk = model.solve(sw=keep)
        test[~keep] = (model.S @ pk - model.t)[~keep]
    log("held group source rms", float(np.sqrt(np.mean(abs(test) ** 2))))

    boot = []
    for j in range(n_boots):
        wt = rng.poisson(1, len(inputs.e)) * inputs.ok
        sw = rng.poisson(1, len(fam))[ii]
        boot.append(model.solve(weight=wt, sw=sw, start=p))
        if j % 10 == 0:
            log(j)

    paths.dm.mkdir(parents=True, exist_ok=True)
    np.savez(
        paths.dm / "ensemble.npz",
        base=model.base,
        params=pp,
        names=names,
        boots=boot,
        cv=test,
        outer=np.array(pp) @ model.B,
    )
    (paths.dm / "fit.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
