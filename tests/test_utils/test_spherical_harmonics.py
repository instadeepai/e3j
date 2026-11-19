# Copyright (c) 2026 InstaDeep Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""`norm_s2` must stay finite and accurate across the whole float64 range.

Regression test for the `bifact_odd_overflow` report: the norm used to be
computed as a factorial quotient whose numerator left the float64 range at
`l = 85`, so `norm_s2(l)` returned `0.0` for `85 <= l <= 149` and `nan` from
`l = 150` although the true value is a smooth O(1) function of `l`.
"""

import numpy as np
import pytest

from e3j.utils.spherical_harmonics import norm_s2

# sqrt(4*pi*(2l)!!/(2l+1)!!), evaluated with exact integer bifactorials at
# 60 significant digits (gold values, independent of the implementation).
GOLD = {
    0: 3.544907701811032054596335,
    1: 2.894405018233070637452059,
    2: 2.588834550074265672053368,
    5: 2.154558534371176325179768,
    84: 1.099871638169259432359574,
    # former overflow boundary: numerator (2l+1)! leaves float64 at l = 85
    85: 1.096650923676135068480422,
    100: 1.053333276326598657558955,
    149: 9.539718140779594628750628e-1,
    150: 9.523858249278220067324408e-1,
    170: 9.231815318686516767275894e-1,
    340: 7.767270088874149257633010e-1,
}


@pytest.mark.parametrize("l", sorted(GOLD))
def test_norm_s2_matches_exact_value(l: int):
    got = float(norm_s2(l))
    assert np.isfinite(got)
    assert got == pytest.approx(GOLD[l], rel=1e-15)


def test_norm_s2_is_finite_and_decreasing_beyond_the_old_boundary():
    ls = np.arange(85, 401)
    norms = np.array([float(norm_s2(l)) for l in ls])
    assert np.isfinite(norms).all()
    assert (norms > 0).all()
    assert (np.diff(norms) < 0).all()
    # 0 <= norm_s2(l) <= sqrt(4*pi), and it decays like l**-1/4
    assert norms[0] < np.sqrt(4 * np.pi)
    assert 0.7 < norms[-1] < 0.8
