"""The shared profile-likelihood interval helpers (evip/_profile.py)."""

import math

import pytest
from scipy import stats

from evip._profile import Profile, profile_ci


def _quadratic_profile(est, s):
    # lp(z) = -(z - est)^2 / (2 s^2) after minimising over the nuisance parameter
    def nll_given(z):
        return lambda th: (z - est) ** 2 / (2 * s ** 2) + (th[0] - 1.0) ** 2
    return Profile(nll_given, [0.0])


@pytest.mark.parametrize("conf", [0.9, 0.95, 0.99])
def test_profile_ci_finds_the_exact_endpoints(conf):
    est, s = 3.0, 0.7
    half = s * math.sqrt(stats.chi2.ppf(conf, 1))
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, conf, s, fallback_step=1.0)
    assert res.lower == pytest.approx(est - half, rel=1e-8)
    assert res.upper == pytest.approx(est + half, rel=1e-8)
    assert res.method == "likelihood" and res.estimate == est and res.max_loglik == 0.0


def test_profile_ci_respects_the_lower_limit_and_records_display_points():
    est, s = 1.0, 0.7
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, 0.95, s, fallback_step=1.0,
                     lower_limit=0.5, display_points=[0.9, 1.1, 2.5])
    assert res.lower == 0.5                      # the profile is still above the cut-off there
    assert {0.9, 1.1, 2.5} <= set(res.profile["x"])


@pytest.mark.parametrize("se", [math.nan, math.inf, 0.0, -1.0])
def test_profile_ci_brackets_with_the_fallback_step_when_the_se_is_unusable(se):
    est, s = 3.0, 0.7
    half = s * math.sqrt(stats.chi2.ppf(0.95, 1))
    res = profile_ci(_quadratic_profile(est, s), est, 0.0, 0.95, se, fallback_step=0.05)
    assert (res.lower, res.upper) == pytest.approx((est - half, est + half), rel=1e-8)
