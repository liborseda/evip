"""Shape of the public API (names, modules); no numerics."""

import pkgutil

import evip


def test_package_pot_is_the_function():
    import evip.plot  # noqa: F401  (importing submodules must not rebind it)
    assert callable(evip.pot) and evip.pot.__module__ == "evip.potpp"


def test_no_module_shares_its_name_with_a_public_name():
    # the old evip.pot (module) vs evip.pot (function) clash, in general
    modules = {m.name for m in pkgutil.iter_modules(evip.__path__)}
    assert modules.isdisjoint(evip.__all__)


def test_all_names_resolve():
    assert all(hasattr(evip, name) for name in evip.__all__)


def test_convergence_code_and_converged_flag():
    import copy

    import numpy as np

    rng = np.random.default_rng(0)
    x = rng.exponential(size=600)
    fits = [
        evip.gpd(x, threshold=1.0),
        evip.gev(rng.gumbel(size=300), block=10),
        evip.gumbel(rng.gumbel(size=300), block=10),
        evip.pot(x, threshold=1.0),
        evip.gpdbiv(x, x + rng.exponential(size=x.size), ne1=60, ne2=60),
    ]
    for fit in fits:
        assert fit.convergence == 0          # R's code: 0 is success
        assert fit.converged is True         # ... which reads as a bool
        failed = copy.copy(fit)
        failed.convergence = 1               # R: iteration limit reached
        assert failed.converged is False
    pwm = evip.gpd(x, threshold=1.0, method="pwm")   # no optimiser ran
    assert pwm.convergence is None and pwm.converged is None
