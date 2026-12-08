"""Standalone partially-stirred reactor (PaSR) for a scramjet cavity flameholder.

A Python port of Matthew Bonanni's C++ PaSR code (``IhmeGroup/PaSR``, MIT,
Copyright (c) 2023 Laboratory of Fluids in Complex Environments), following

    M. Bonanni, A. Norris, M. Ihme, "Analysis of residence time distribution in
    a cavity-stabilized scramjet combustor," Proc. Combust. Inst. 40 (2024)
    105690, doi:10.1016/j.proci.2024.105690.  Code archived on Zenodo,
    doi:10.5281/zenodo.15226175.

The reactor is grid-independent and knows nothing about the surrounding flow; it
is designed to be driven by a caller (for later coupling in sub-issue #131 and
offline tabulation in #132).
"""

from __future__ import annotations

from stanshock.models.cavity.mixing import IEM, MixingModel, ModifiedCurl
from stanshock.models.cavity.pasr import (
    AdvanceResult,
    InflowStream,
    PartiallyStirredReactor,
    ParticleEnsemble,
    Recycler,
    increment_age,
)
from stanshock.models.cavity.rtd import (
    EmpiricalRTD,
    ExponentialRTD,
    GammaRTD,
    InverseGaussianRTD,
    RecirculationRTD,
    ResidenceTimeDistribution,
)

__all__ = [
    "IEM",
    "AdvanceResult",
    "EmpiricalRTD",
    "ExponentialRTD",
    "GammaRTD",
    "InflowStream",
    "InverseGaussianRTD",
    "MixingModel",
    "ModifiedCurl",
    "PartiallyStirredReactor",
    "ParticleEnsemble",
    "RecirculationRTD",
    "Recycler",
    "ResidenceTimeDistribution",
    "increment_age",
]
