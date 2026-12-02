"""Likelihood revision: a calibrated objective for the v4 cruise fit.

Campaign spec: ``docs/experiments/likelihood-revision.md``. Sandbox package.

Modules: :mod:`.data` (the four cases' windows and pools, exactly as the
incumbent builders make them), :mod:`.twin` (incumbent payloads and their
rendered twins), :mod:`.groups` (the cell -> group map, dispersion classes and
the structural weights), :mod:`.objective` (the arms O0, O0u, O1, CW, CWu, CWm,
CW2 on top of :class:`experiments.noise_model.flight_v4.FlightV4Model`) and
:mod:`.optim` (the two plain optimisers). CLI: ``scripts/lr_fit.py``.
"""
