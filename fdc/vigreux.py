"""
fdc.vigreux
===========

Vigreux column: an empty glass tube with rings of indentations pressed in from
the wall.  The indentations force the rising vapour to swirl past the thin film
of reflux running down the wall, which gives a little rectification for almost
no pressure drop and almost no hold-up.  It is the alternative to the packed
bed of ``packing.py`` when the charge is small or the vacuum is deep.

Corr-map position
-----------------
Same drivers and the same outputs as the packed column, so the rest of the
engine can treat it as another column type:
Drivers : V06 (heater power), V05 (R), V12 (fluid properties), geometry below
Solves  : V20 (HETP), V18 (hold-up), V16 / V17 (vapour load, pressure drop,
          % flooding), V21 (column height).  Every result is returned in the
          container the packed-bed code already uses (``ColumnGeometry``,
          ``HETPResult``, ``HoldupResult``, ``HydraulicsResult``) so the app,
          plots and batch simulation need only a switch, not new fields.

Geometry (from the glassware)
-----------------------------
* Total height 29 cm, of which the indented (mass-transfer) zone is 18.5 cm,
  the lower section (including the ground joint) 7.5 cm, and the rest, 3 cm,
  above the zone.
* 24 indentations in 8 rings of 3, 2.5 cm apart (7 gaps = 17.5 cm, plus the
  ~1 cm height of the last ring = 18.5 cm: the zone height).
* Outer circumference 12 cm, so OD = 12 / pi = 38.2 mm.  The inner diameter
  follows from the wall thickness (ASSUMPTION 2 mm -> ID about 34 mm).
* Indentations reach about 1 cm into the bore.

Model
-----
* HETP    : empirical.  Lab Vigreux columns give roughly one theoretical plate
            per 8-12 cm of indented length at low boil-up.  A constant HETP
            (ASSUMPTION 90 mm) times the calibration multiplier ``k_hetp``.
* Hold-up : (dynamic) Nusselt falling film on the whole wall, thickness
            delta = (3 mu Gamma / (rho^2 g))^(1/3), Gamma = L / (pi D);
            (static) a small pool held at each indentation (ASSUMPTION
            0.05 mL each).  ``HoldupModel.k_dynamic`` / ``k_static`` scale them.
* Pressure drop : each ring narrows the free area to beta = A_free / A; the
            vapour loses a contraction plus a Borda-Carnot expansion head,
            K = 0.5 (1 - beta) + (1 - beta)^2 on the throat velocity u / beta,
            plus Darcy wall friction along the indented zone.
* Flooding: Kutateladze form of the counter-current flooding limit in a
            vertical tube, sqrt(Ku_g) + sqrt(Ku_l) = C, evaluated on the free
            area of a ring (the throat).  C = 1.79 is the literature value for
            a clean tube; see Known limitations.

Conventions
-----------
SI inside (m, kg, s, Pa); the spec takes mm for the cross-section, m for
heights, like ``packing.py``.  % flooding is actual / flooding vapour rate at
constant L/V, as in ``hydraulics.py``.

Known limitations
-----------------
* HETP is a rule of thumb, the least certain number here: no load dependence
  is modelled (real Vigreux HETP rises with boil-up).  Calibrate ``k_hetp``
  against one measured separation.
* The indentation blockage (triangular tongue, ASSUMPTION width 8 mm) and the
  pool volume are guesses from the drawing; measure them if the pressure drop
  or hold-up matters.
* Kutateladze's C is for a clean tube.  Dents catch liquid, so a real
  Vigreux probably floods earlier: lower ``flood_coeff`` after the first
  observed flooding.  The pressure drop ignores the liquid in the dents
  and is a lower bound (use ``k_ring`` to calibrate).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

from .hetp import HETPModel, HETPResult
from .holdup import G, HoldupModel, HoldupResult, InternalFlows
from .hydraulics import MBAR_PER_PA, PERCENT_FLOOD_WARN, HydraulicsResult
from .packing import ColumnGeometry
from .properties.fluids import FluidProps

# --------------------------------------------------------------------------
# Constants and defaults (all ASSUMPTIONS unless a source is named)
# --------------------------------------------------------------------------

VIGREUX_HETP_M = 0.09            # rule of thumb: ~1 theoretical plate per 8-12 cm
POOL_ML_PER_INDENT = 0.05        # liquid held at one indentation [mL] (a ~5 mm drop)
KUTATELADZE_C = 1.79             # sqrt(Ku_g) + sqrt(Ku_l) at flooding, clean vertical tube
RE_TURBULENT = 2300.0            # laminar / turbulent switch for wall friction
BETA_MIN = 0.30                  # below this the rings block too much of the bore


# --------------------------------------------------------------------------
# Specification and geometry
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class VigreuxSpec:
    """The glassware, as measured.  Defaults are the 29 cm column on the bench.

    H_total_m        : overall height of the column body [m].
    H_eff_m          : height of the indented (mass-transfer) zone [m].
    H_below_m        : section below the zone, including the joint [m].
    circumference_mm : outer circumference [mm] (OD = circumference / pi).
    wall_mm          : glass wall thickness [mm] (ASSUMPTION).
    n_indent         : total number of indentations.
    n_rings          : number of rings (indentations per ring = n_indent / n_rings).
    ring_pitch_m     : spacing between rings [m].
    indent_depth_mm  : how far an indentation reaches into the bore [mm].
    indent_width_mm  : width of an indentation at the wall [mm] (ASSUMPTION);
                       with the depth it sets the blocked area (triangle).
    """

    H_total_m: float = 0.29
    H_eff_m: float = 0.185
    H_below_m: float = 0.075
    circumference_mm: float = 120.0
    wall_mm: float = 2.0
    n_indent: int = 24
    n_rings: int = 8
    ring_pitch_m: float = 0.025
    indent_depth_mm: float = 10.0
    indent_width_mm: float = 8.0

    def __post_init__(self):
        positives = (self.H_total_m, self.H_eff_m, self.H_below_m, self.circumference_mm,
                     self.wall_mm, self.ring_pitch_m, self.indent_depth_mm, self.indent_width_mm)
        if min(positives) <= 0 or self.n_indent < 1 or self.n_rings < 1:
            raise ValueError("All Vigreux dimensions and counts must be positive.")
        if self.n_indent % self.n_rings:
            raise ValueError(f"{self.n_indent} indentations do not split evenly into {self.n_rings} rings.")
        if self.H_eff_m + self.H_below_m > self.H_total_m + 1e-9:
            raise ValueError("Indented zone plus lower section is taller than the whole column.")
        if (self.n_rings - 1) * self.ring_pitch_m > self.H_eff_m + 1e-9:
            raise ValueError("The rings do not fit inside the indented zone.")
        if self.ID_mm <= 0 or self.indent_depth_mm >= self.ID_mm / 2.0:
            raise ValueError("Indentations must be shorter than the bore radius.")

    # derived dimensions
    @property
    def OD_mm(self) -> float:
        return self.circumference_mm / math.pi

    @property
    def ID_mm(self) -> float:
        return self.OD_mm - 2.0 * self.wall_mm

    @property
    def n_per_ring(self) -> int:
        return self.n_indent // self.n_rings

    @property
    def H_top_m(self) -> float:
        """Plain tube above the indented zone [m]."""
        return self.H_total_m - self.H_eff_m - self.H_below_m


@dataclass(frozen=True)
class VigreuxGeometry(ColumnGeometry):
    """``ColumnGeometry`` for a Vigreux column, plus the ring details.

    The inherited fields are filled so existing code keeps working:
    ``H_pack_m`` is the indented zone (the part that gives stages), ``H_col_m``
    the whole body, ``eps`` 1 (empty tube), ``m_pack_kg`` 0.
    """

    spec: VigreuxSpec
    n_rings: int
    n_indent: int
    ring_pitch_m: float
    indent_depth_m: float
    A_free_ring_m2: float        # free flow area at a ring (the throat)
    beta: float                  # A_free / A at a ring
    H_below_m: float
    H_top_m: float


def vigreux_geometry(spec: VigreuxSpec = VigreuxSpec()) -> VigreuxGeometry:
    """Bore, areas, free area at the rings and heights of the Vigreux column."""
    D = spec.ID_mm / 1000.0
    area = math.pi * D ** 2 / 4.0

    # each indentation is treated as a triangular tongue: width x depth / 2
    blocked = spec.n_per_ring * 0.5 * (spec.indent_width_mm / 1000.0) * (spec.indent_depth_mm / 1000.0)
    A_free = area - blocked
    beta = A_free / area
    if beta < BETA_MIN:
        raise ValueError(f"The rings would block {1 - beta:.0%} of the bore; check the indentation size.")

    V_bed = area * spec.H_eff_m
    return VigreuxGeometry(
        kind="vigreux", D_m=D, H_pack_m=spec.H_eff_m, size_m=spec.indent_depth_mm / 1000.0,
        eps=1.0, a_m2_m3=4.0 / D, d_equiv_m=D, rho_bulk=0.0, wall_ratio=float("nan"),
        area_m2=area, V_bed_m3=V_bed, V_free_m3=V_bed, m_pack_kg=0.0,
        H_col_m=spec.H_total_m, l_over_d=spec.H_eff_m / D,
        spec=spec, n_rings=spec.n_rings, n_indent=spec.n_indent, ring_pitch_m=spec.ring_pitch_m,
        indent_depth_m=spec.indent_depth_mm / 1000.0, A_free_ring_m2=A_free, beta=beta,
        H_below_m=spec.H_below_m, H_top_m=spec.H_top_m)


# --------------------------------------------------------------------------
# HETP
# --------------------------------------------------------------------------

def vigreux_hetp(geom: VigreuxGeometry, fluid: FluidProps, flows: InternalFlows,
                 alpha: float, model: HETPModel = HETPModel()) -> HETPResult:
    """HETP of the indented zone (same call signature as ``hetp.hetp``).

    The film-theory fields of ``HETPResult`` do not apply to an empty tube and
    are returned as NaN; only ``hetp_m`` and ``hetp_over_d`` (HETP / bore) mean
    anything here.
    """
    if alpha <= 1.0:
        raise ValueError("Relative volatility must exceed 1.")
    if flows.m_vapour <= 0.0:
        raise ValueError("No vapour flow: heater power must be positive.")
    if flows.m_reflux <= 0.0:
        raise ValueError("No reflux (R = 0): the column does no rectification, HETP is undefined.")

    h = model.k_hetp * VIGREUX_HETP_M
    nan = float("nan")
    return HETPResult(hetp_m=h, H_G_m=nan, H_L_m=nan, H_OG_m=nan, lam=nan, liquid_resistance=nan,
                      wetted_fraction=nan, k_L_m_s=nan, k_G_m_s=nan, D_G_m2_s=nan, D_L_m2_s=nan,
                      hetp_over_d=h / geom.D_m)


# --------------------------------------------------------------------------
# Hold-up
# --------------------------------------------------------------------------

def vigreux_holdup(geom: VigreuxGeometry, fluid: FluidProps, flows: InternalFlows,
                   model: HoldupModel = HoldupModel()) -> HoldupResult:
    """Liquid held in the column: wall film (dynamic) plus the pools at the dents (static).

    Volumes are also expressed per m3 of the column body (``geom.area_m2 x
    H_col_m``), so ``h_total`` and ``saturation`` read like the packed-bed ones.
    ``model.k_dynamic`` scales the film and ``model.k_static`` the pools.
    """
    Q_L = flows.m_reflux / fluid.rho_L                          # liquid volumetric flow [m3/s]
    u_L = Q_L / geom.area_m2

    # Nusselt film on the whole wall: delta = (3 mu Gamma / (rho^2 g))^(1/3)
    mu = fluid.mu_L * 1.0e-3                                    # Pa.s
    gamma = flows.m_reflux / (math.pi * geom.D_m)               # kg/(m s) of wall perimeter
    delta = (3.0 * mu * gamma / (fluid.rho_L ** 2 * G)) ** (1.0 / 3.0) if gamma > 0 else 0.0
    V_film = model.k_dynamic * math.pi * geom.D_m * delta * geom.H_col_m
    V_pool = model.k_static * geom.n_indent * POOL_ML_PER_INDENT * 1.0e-6

    V_ref = geom.area_m2 * geom.H_col_m
    V_liq = V_film + V_pool
    tau_d = V_film / Q_L if Q_L > 0 else math.inf
    tau_t = V_liq / Q_L if Q_L > 0 else math.inf
    return HoldupResult(u_L_m_s=u_L, h_static=V_pool / V_ref, h_dynamic=V_film / V_ref,
                        h_total=V_liq / V_ref, saturation=V_liq / V_ref, V_liquid_m3=V_liq,
                        mass_kg=V_liq * fluid.rho_L, tau_dynamic_s=tau_d, tau_total_s=tau_t)


# --------------------------------------------------------------------------
# Pressure drop and flooding
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class VigreuxHydraulicsModel:
    """Calibration constants of the Vigreux hydraulics.

    k_ring      : multiplier on the loss of each ring (1 = contraction + expansion).
    k_friction  : multiplier on the wall friction along the indented zone.
    flood_coeff : C in sqrt(Ku_g) + sqrt(Ku_l) = C; lower it if the column
                  floods earlier than predicted.
    """

    k_ring: float = 1.0
    k_friction: float = 1.0
    flood_coeff: float = KUTATELADZE_C

    def __post_init__(self):
        if min(self.k_ring, self.k_friction, self.flood_coeff) <= 0:
            raise ValueError("Model constants must be positive.")


def vigreux_pressure_gradient(geom: VigreuxGeometry, fluid: FluidProps, u_V: float,
                              model: VigreuxHydraulicsModel = VigreuxHydraulicsModel()) -> float:
    """Mean pressure gradient [Pa/m] over the indented zone at superficial velocity ``u_V``.

    Ring losses (contraction + expansion on the throat velocity) plus Darcy
    friction on the wall; the liquid in the dents is not included.
    """
    if u_V <= 0.0:
        return 0.0
    beta = geom.beta
    u_throat = u_V / beta
    K_ring = 0.5 * (1.0 - beta) + (1.0 - beta) ** 2
    dp_rings = model.k_ring * geom.n_rings * K_ring * 0.5 * fluid.rho_V * u_throat ** 2

    Re = fluid.rho_V * u_V * geom.D_m / (fluid.mu_V * 1.0e-3)
    f = 64.0 / Re if Re < RE_TURBULENT else 0.316 * Re ** -0.25        # Darcy factor (Blasius when turbulent)
    dp_wall = model.k_friction * f * (geom.H_pack_m / geom.D_m) * 0.5 * fluid.rho_V * u_V ** 2
    return (dp_rings + dp_wall) / geom.H_pack_m


def _kutateladze_sum(m_V: float, reflux_fraction: float, geom: VigreuxGeometry, fluid: FluidProps) -> float:
    """sqrt(Ku_g) + sqrt(Ku_l) at the throat for vapour flow ``m_V`` [kg/s] and L/V = ``reflux_fraction``."""
    sigma = fluid.sigma * 1.0e-3                                        # N/m
    d_rho = fluid.rho_L - fluid.rho_V
    if sigma <= 0.0 or d_rho <= 0.0:
        raise ValueError("Surface tension and liquid-vapour density difference must be positive.")
    scale = (G * sigma * d_rho) ** 0.25
    j_g = m_V / (fluid.rho_V * geom.A_free_ring_m2)                     # superficial velocities at the throat
    j_l = m_V * reflux_fraction / (fluid.rho_L * geom.A_free_ring_m2)
    ku_g = j_g * math.sqrt(fluid.rho_V) / scale
    ku_l = j_l * math.sqrt(fluid.rho_L) / scale
    return math.sqrt(ku_g) + math.sqrt(ku_l)


def vigreux_flooding_vapour_rate(reflux_fraction: float, geom: VigreuxGeometry, fluid: FluidProps,
                                 model: VigreuxHydraulicsModel = VigreuxHydraulicsModel()) -> float:
    """Vapour flow [kg/s] at which the column floods, at constant L/V.

    Both Kutateladze numbers grow with the square root of the flow, so the
    flooding rate is closed-form: no search is needed.
    """
    per_root_flow = _kutateladze_sum(1.0, reflux_fraction, geom, fluid)    # value at m_V = 1 kg/s
    return (model.flood_coeff / per_root_flow) ** 2


def vigreux_state_at_vapour_rate(m_V: float, reflux_fraction: float, geom: VigreuxGeometry,
                                 fluid: FluidProps, hold_model: HoldupModel = HoldupModel(),
                                 model: VigreuxHydraulicsModel = VigreuxHydraulicsModel()):
    """Hold-up, superficial velocity and pressure gradient at vapour flow ``m_V``.

    Same return shape as ``hydraulics._state_at_vapour_rate``: the gradient is
    ``None`` when the column is flooded, so the batch simulation can stop on it.
    """
    flows = InternalFlows(m_V, m_V * reflux_fraction, m_V * (1.0 - reflux_fraction))
    hold = vigreux_holdup(geom, fluid, flows, hold_model)
    u_V = m_V / (fluid.rho_V * geom.area_m2)
    flooded = m_V >= vigreux_flooding_vapour_rate(reflux_fraction, geom, fluid, model)
    return hold, u_V, None if flooded else vigreux_pressure_gradient(geom, fluid, u_V, model)


def vigreux_hydraulics(geom: VigreuxGeometry, fluid: FluidProps, flows: InternalFlows,
                       hold_model: HoldupModel = HoldupModel(),
                       model: VigreuxHydraulicsModel = VigreuxHydraulicsModel()) -> HydraulicsResult:
    """Vapour load, pressure drop, pot pressure and % flooding (as ``hydraulics.column_hydraulics``)."""
    if flows.m_vapour <= 0.0:
        raise ValueError("No vapour flow: heater power must be positive.")
    phi = flows.m_reflux / flows.m_vapour
    hold, u_V, dpdz = vigreux_state_at_vapour_rate(flows.m_vapour, phi, geom, fluid, hold_model, model)
    m_flood = vigreux_flooding_vapour_rate(phi, geom, fluid, model)
    pct = 100.0 * flows.m_vapour / m_flood
    F = u_V * math.sqrt(fluid.rho_V)
    F_flood = (m_flood / (fluid.rho_V * geom.area_m2)) * math.sqrt(fluid.rho_V)

    nan = float("nan")
    flooded = dpdz is None
    if flooded:
        warnings.warn("The column is flooded at this heater power and reflux: no stable "
                      "operating point. Lower the power or the boil-up.", stacklevel=2)
    elif pct > PERCENT_FLOOD_WARN:
        warnings.warn(f"Operating at {pct:.0f}% of flooding: expect unstable operation.", stacklevel=2)

    dp_total = nan if flooded else dpdz * geom.H_pack_m
    return HydraulicsResult(
        u_V_m_s=u_V, F_factor=F,
        dp_dry_pa_m=vigreux_pressure_gradient(geom, fluid, u_V, model),
        dp_pa_m=nan if flooded else dpdz, dp_total_pa=dp_total,
        dp_total_mbar=nan if flooded else dp_total * MBAR_PER_PA,
        p_pot_mbar=nan if flooded else fluid.p_mbar + dp_total * MBAR_PER_PA,
        holdup_loaded=nan if flooded else hold.h_total,
        flooded=flooded, m_flood_kg_s=m_flood, percent_flood=pct, F_flood=F_flood)


# --------------------------------------------------------------------------
# Demo / smoke test:  python -m fdc.vigreux
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from .holdup import internal_flows
    from .packing import PackingSpec, column_geometry
    from .hetp import hetp, stages_available
    from .hydraulics import column_hydraulics
    from .holdup import liquid_holdup
    from .properties.feed import DEFAULT_WPPO_TBP, TBPCurve, characterise_feed
    from .properties.fluids import Components, mixture_properties
    from .properties.vle import analyse_cut
    from .stages import SeparationSpec, cut_stage_requirement

    warnings.simplefilter("ignore")
    g = vigreux_geometry()
    s = g.spec
    print(f"Vigreux: OD {s.OD_mm:.1f} mm, ID {s.ID_mm:.1f} mm | zone {s.H_eff_m * 100:.1f} cm, "
          f"below {s.H_below_m * 100:.1f} cm, above {s.H_top_m * 100:.1f} cm, total {s.H_total_m * 100:.0f} cm")
    print(f"  {g.n_indent} indentations in {g.n_rings} rings of {s.n_per_ring}, free area at a ring "
          f"{g.beta:.0%} of the bore, L/D (zone) {g.l_over_d:.1f}\n")

    # same cut, pressure and heater as the packed-column demos
    feed = characterise_feed(TBPCurve.from_points(DEFAULT_WPPO_TBP), n_cuts=30, sg_feed=0.80)
    comps = Components.from_feed(feed)
    p_mbar, T_lo, T_hi, R, q = 100.0, 150.0, 250.0, 5.0, 100.0
    cut = analyse_cut(feed, T_lo, T_hi, p_mbar)
    _, x_cut = feed.cut_composition(T_lo, T_hi)
    fluid = mixture_properties(comps, x_cut, cut.T_hi_c, p_mbar)
    flows = internal_flows(q, fluid.latent_kj_kg, R)
    req = cut_stage_requirement(feed, T_lo, T_hi, p_mbar, R, SeparationSpec())
    gov = max(req.boundaries, key=lambda b: b.N_total)
    print(f"Cut {T_lo:.0f}-{T_hi:.0f} C at {p_mbar:.0f} mbar, R = {R:.0f}, {q:.0f} W: "
          f"{req.N_total:.1f} stages needed (R_min {req.R_min:.2f})\n")

    pk = column_geometry(PackingSpec("glass_beads", 5.0), D_mm=50.0, H_pack_m=0.60)
    rows = (("Vigreux 29 cm", g, vigreux_hetp(g, fluid, flows, gov.alpha),
             vigreux_holdup(g, fluid, flows), vigreux_hydraulics(g, fluid, flows)),
            ("5 mm beads 50 mm x 0.60 m", pk, hetp(pk, fluid, flows, gov.alpha),
             liquid_holdup(pk, fluid, flows), column_hydraulics(pk, fluid, flows)))
    print(f"{'column':<27} {'HETP/mm':>8} {'stages':>7} {'hold-up/g':>10} {'dP/mbar':>8} {'% flood':>8}")
    for name, geo, h, ho, hy in rows:
        print(f"{name:<27} {h.hetp_m * 1000:8.0f} {stages_available(geo.H_pack_m, h.hetp_m):7.1f} "
              f"{ho.mass_kg * 1000:10.1f} {hy.dp_total_mbar:8.4f} {hy.percent_flood:8.0f}")

    print("\nVigreux flooding against heater power (R = 5):")
    for qq in (50, 100, 200, 400, 800, 1600):
        fl = internal_flows(float(qq), fluid.latent_kj_kg, R)
        hy = vigreux_hydraulics(g, fluid, fl)
        print(f"  {qq:5d} W: {hy.percent_flood:6.1f} % of flooding" + ("  FLOODED" if hy.flooded else ""))
