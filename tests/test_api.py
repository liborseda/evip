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
