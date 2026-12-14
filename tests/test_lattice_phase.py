# -*- coding: utf-8 -*-
"""
test_lattice_phase.py
Lattice phase φ(t) in V_lattice = 2 Ω_l sin²(k_l z + φ).

  TestPotential  — static and time-dependent phase give 2 Ω_l sin²(k_l z + φ),
                   zero phase reproduces the old lattice, the RHS follows φ(t).
  TestBuilder    — [lattice_phase] → float or callable: ramp, jump, shaking.
  TestSolver     — dt resolves the shaking, ground-state cache and output name.
  TestSweep      — the sweep generator routes the keys and counts ground states.

Run with:
    pytest tests/test_lattice_phase.py -v
"""

import sys
import tomllib
from pathlib import Path

import numpy as np
from numpy import pi
import pytest

from bec_gp_solver.config_loader import _build_lattice_phase
from bec_gp_solver.geometry import GeometryCart
from bec_gp_solver.gp_equation import (_build_lattice_potential, get_rhs,
                                       get_ip_rhs)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from run_simulation import (build_output_stem, _cap_dt_for_modulation,   # noqa: E402
                            _gs_cache_key, _gs_filename)
import generate_sweep_files as gen                                       # noqa: E402

T_UNIT = 1.474e-4
K_L    = 0.75


def _geo(nz=128):
    return GeometryCart(sizes=(nz,), lengths=(4 * 2 * pi / K_L,))


def _cfg(ramp_ms=0.0, phase=None):
    cfg = {'constants': {'f_recoil': 1960.0},
           'geometry': {'kind': '1d_cart'}, 'trap': {'fz': 30.0},
           'system': {'n_atoms': 1.0}, 'spin_orbit': {'omega_r': 2.7},
           'simulation': {'mode': 'gpe'},
           'sweep': {'sample': 1, 'delta_start_hz': 0.0, 'delta_end_hz': 0.0,
                     'ramp_time_ms': ramp_ms, 'omega_l_start': 0.5,
                     'omega_l_end': 0.5, 'total_time_ms': 18.0}}
    if phase is not None:
        cfg['lattice_phase'] = phase
    return cfg


class TestPotential:

    def test_static_phase_formula(self):
        geo = _geo()
        z,  = geo.grids
        V   = _build_lattice_potential(geo, 0.7, K_L, 0.4)
        np.testing.assert_allclose(V, 2 * 0.7 * np.sin(K_L * z + 0.4)**2)

    def test_zero_phase_is_the_old_lattice(self):
        geo = _geo()
        np.testing.assert_array_equal(_build_lattice_potential(geo, 0.7, K_L),
                                      _build_lattice_potential(geo, 0.7, K_L, 0.0))

    def test_phase_pi_is_a_full_period(self):
        geo = _geo()
        np.testing.assert_allclose(_build_lattice_potential(geo, 0.7, K_L, pi),
                                   _build_lattice_potential(geo, 0.7, K_L, 0.0),
                                   atol=1e-12)

    @pytest.mark.parametrize('strength', [0.7, lambda t: 0.2 + 0.1 * t])
    def test_callable_phase_matches_static(self, strength):
        geo   = _geo()
        phase = lambda t: 0.3 * t - 1.1
        V_fn  = _build_lattice_potential(geo, strength, K_L, phase)
        assert callable(V_fn)
        for t in (0.0, 0.8, 5.0):
            s = strength(t) if callable(strength) else strength
            np.testing.assert_allclose(
                V_fn(t), _build_lattice_potential(geo, s, K_L, phase(t)),
                atol=1e-12)

    def test_minimum_moves_to_minus_z(self):
        """Minima at z = (nπ - φ)/k_l: a small positive φ shifts them left."""
        geo = GeometryCart(sizes=(4096,), lengths=(2 * pi / K_L,))
        z,  = geo.grids
        V0  = _build_lattice_potential(geo, 1.0, K_L, 0.0)
        V1  = _build_lattice_potential(geo, 1.0, K_L, 0.2)
        near = np.abs(z) < 1.0
        z0  = z[near][np.argmin(V0[near])]
        z1  = z[near][np.argmin(V1[near])]
        assert np.isclose(z1 - z0, -0.2 / K_L, atol=2 * (z[1] - z[0]))

    def test_rhs_follows_phase(self):
        """get_rhs/get_ip_rhs with φ(t) equal the static-φ RHS at that t."""
        geo  = _geo(64)
        rng  = np.random.default_rng(0)
        psi  = rng.normal(size=128) + 1j * rng.normal(size=128)
        kw   = dict(n_components=2, sigma_z=np.array([1.0, -1.0]), detuning=0.1,
                    q_zeeman=np.zeros(2), omega_r=1.0, g_matrix=np.eye(2),
                    n_atoms=1.0, wz=0.1, lattice_strength=0.6, k_l=K_L)
        phase = lambda t: 2.0 * t
        t = 0.35
        expect = get_rhs(geo, lattice_phase=phase(t), **kw)(t, psi)
        np.testing.assert_allclose(get_rhs(geo, lattice_phase=phase, **kw)(t, psi),
                                   expect, atol=1e-12)
        _, N_fn  = get_ip_rhs(geo, lattice_phase=phase, **kw)
        _, N_ref = get_ip_rhs(geo, lattice_phase=phase(t), **kw)
        np.testing.assert_allclose(N_fn(t, psi), N_ref(t, psi), atol=1e-12)


class TestBuilder:

    def test_no_section_is_zero_float(self):
        phi = _build_lattice_phase(_cfg(), T_UNIT)
        assert phi == 0.0 and not callable(phi)

    def test_constant_phase_is_float(self):
        phi = _build_lattice_phase(_cfg(phase={'phase_start': 0.5}), T_UNIT)
        assert phi == 0.5 and not callable(phi)

    def test_ramp(self):
        phi = _build_lattice_phase(
            _cfg(ramp_ms=2.0, phase={'phase_start': 0.0, 'phase_end': pi}), T_UNIT)
        t_ramp = 2e-3 / T_UNIT
        assert phi(0.0) == 0.0
        assert np.isclose(phi(t_ramp / 2), pi / 2)
        assert np.isclose(phi(3 * t_ramp), pi)
        assert phi.modulation_omega == 0.0

    def test_jump(self):
        phi = _build_lattice_phase(
            _cfg(ramp_ms=0.0, phase={'phase_start': 0.2, 'phase_end': 1.0}), T_UNIT)
        assert phi(0.0) == 0.2
        assert phi(1e-9) == 1.0

    def test_shaking(self):
        phase = {'phase_start': 0.3, 'phase_amplitude': 0.1,
                 'phase_frequency_hz': 500.0}
        phi = _build_lattice_phase(_cfg(phase=phase), T_UNIT)
        w   = 2 * pi * 500.0 * T_UNIT
        assert np.isclose(phi.modulation_omega, w)
        assert phi(0.0) == 0.3                                  # starts at φ(0)
        assert np.isclose(phi(pi / (2 * w)), 0.4)               # quarter period


class TestSolver:

    def test_dt_capped_by_shaking(self):
        phase = {'phase_amplitude': 0.1, 'phase_frequency_hz': 2000.0}
        phi   = _build_lattice_phase(_cfg(phase=phase), T_UNIT)
        cap   = 2 * pi / phi.modulation_omega / 20
        assert np.isclose(_cap_dt_for_modulation(10.0, 0.0, None, phi), cap)
        assert _cap_dt_for_modulation(10.0, 0.0, None, 0.0) == 10.0

    def test_gs_key_unchanged_at_zero_phase(self):
        """Ground states cached before the phase existed are still found."""
        plain = _cfg()
        zero  = _cfg(phase={'phase_start': 0.0, 'phase_end': 1.0,
                            'phase_amplitude': 0.2, 'phase_frequency_hz': 50.0})
        assert _gs_cache_key(zero) == _gs_cache_key(plain)
        assert _gs_filename(zero) == _gs_filename(plain)

    def test_gs_key_depends_on_initial_phase(self):
        a = _cfg(phase={'phase_start': 0.5})
        b = _cfg(phase={'phase_start': 0.5, 'phase_end': 2.0})
        assert _gs_cache_key(a) != _gs_cache_key(_cfg())
        assert _gs_cache_key(a) == _gs_cache_key(b)
        assert '_phi_0.500_' in _gs_filename(a)

    def test_output_name(self):
        plain = build_output_stem(_cfg())
        ph    = build_output_stem(_cfg(phase={'phase_start': 0.0, 'phase_end': 3.0,
                                              'phase_amplitude': 0.1,
                                              'phase_frequency_hz': 500.0}))
        assert '_phi_' not in plain
        assert '_phi_0_3_shake_0.1_500hz_mod_0hz_0hz' in ph


class TestSweep:

    @pytest.fixture
    def base(self, tmp_path):
        import tomli_w
        path = tmp_path / 'base.toml'
        with open(path, 'wb') as f:
            tomli_w.dump({'sweep': _cfg()['sweep'],
                          'spin_orbit': {'omega_r': 2.7}}, f)
        return path

    def test_routes_keys_to_lattice_phase(self, base, tmp_path, monkeypatch):
        monkeypatch.setattr(gen, 'SWEEP', {'phase_end': [0.0, pi],
                                           'phase_amplitude': [0.0, 0.1],
                                           'phase_frequency_hz': [100.0]})
        paths = gen.generate_sweep(base, tmp_path / 'sweep')
        assert len(paths) == 4
        seen = set()
        for p in paths:
            with open(p, 'rb') as f:
                ph = tomllib.load(f)['lattice_phase']
            seen.add((ph['phase_end'], ph['phase_amplitude']))
        assert seen == {(e, a) for e in (0.0, pi) for a in (0.0, 0.1)}

    def test_ground_states_counted_by_initial_phase(self, base, tmp_path, monkeypatch):
        monkeypatch.setattr(gen, 'SWEEP', {'phase_start': [0.0, 0.5, 1.0],
                                           'phase_end': [0.0, 2.0],
                                           'phase_amplitude': [0.0, 0.1]})
        gen.generate_sweep(base, tmp_path / 'sweep')
        gs_jobs = (tmp_path / 'sweep' / 'gs_job_list.txt').read_text().split()
        assert len(gs_jobs) == 3
