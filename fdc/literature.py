"""
fdc.literature
==============

Published batch-distillation experiments, kept as data so the model can be
checked against something other than itself, and a runner that replays an
experiment through ``batch_pot.simulate_batch``.

Source of the built-in cases
----------------------------
Zeb, De Somer, Roosen, Knockaert, Abbas-Abadi, Kresovic, Hogie, Van Geem,
De Meester, "Fractional distillation of waste plastic pyrolysis oil for
isolating narrow hydrocarbons cuts", Fuel 379 (2025) 133055, with its SI.
* feed         : ASTM D2887 boiling curve and density, SI Table S1(a).
* procedure    : paper Table 1 and SI Table S1(b): charge, pressure, reflux,
                 heater power (as a fraction of 1200 W), condenser temperature
                 and the atmospheric-equivalent window of every cut.
* measured     : cut yields with standard deviations, SI Table S9; cut purity
                 P_f, paper Table 4 (Peng-Robinson block, experimental column).

The column
----------
A Montz-Pak B1-350 structured packing, 50 mm x 1350 mm.  The paper calibrated
it to ASTM D2892 (10 theoretical trays in total, 2 mbar pressure drop, 6 %
hold-up).  The packing is NOT modelled here (the engine only has glass beads
and steel wool): the measured stage count enters as a HETP,
HETP = H / (N - 1) because the pot is one of the stages, and the measured
hold-up as a fixed mass.  The test is therefore of the VLE, column and
cut-switching logic, not of the packing correlations.

How a case is replayed
----------------------
The experiment changes pressure, reflux, power and condenser temperature from
cut to cut, while ``simulate_batch`` holds one set per run.  So every cut is one
run, started from the residue of the one before (``charge_mol``), collecting
only its own window (``first_cut_lo_c``).  Whatever lighter material is left in
the pot at the start of a cut is collected into it, as in the experiment where
the receiver is switched on head temperature alone.

Known limitations
-----------------
* Paper axis is "vol %" for a curve that ASTM D2887 reports on a mass basis;
  it is read as cumulative mass %.  For oils of density 0.7-0.8 the effect is small.
* Charge in litres is converted to kg with the 15.5 degC density; the oil was
  fed warm (60-70 degC), so the true mass is a little lower.
* "Column hold-up (6 %)" does not say 6 % of what; it is taken as 6 % of the
  charge (the same order as 6 % of the empty column volume).
* Light ends caught in the cold traps are not tracked; in the experiment they
  show up as losses.  The heater efficiency (power that reaches the liquid) is not
  given and is an input (ASSUMPTION 0.70).
* Windows follow SI Table S1(b), which differs from paper Table 1 by 1 degC at
  some edges (289 vs 290, 369 vs 370, 351 vs 350).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np

from .batch_pot import BatchSpec, SimSettings, ThermalModel, simulate_batch
from .holdup import HoldupModel
from .hydraulics import HydraulicsModel
from .packing import ColumnGeometry
from .properties.feed import FeedCharacterisation, TBPCurve, characterise_feed


# --------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CutRecord:
    """One cut of the published procedure and what was measured for it.

    T_lo_c is ``None`` for the first cut (it starts at the IBP).  Temperatures are
    atmospheric-equivalent degC; ``heat_fraction`` is of the case's ``heater_max_w``.
    """

    label: str
    T_lo_c: float | None
    T_hi_c: float
    p_mbar: float
    R: float
    heat_fraction: float
    T_condenser_c: float
    yield_pct: float            # of the charge (mean of triplicates)
    yield_sd: float
    purity_pct: float           # P_f: mass % of the cut inside its own window


@dataclass(frozen=True)
class LiteratureCase:
    """A published experiment: feed, column, procedure and measured results."""

    key: str
    title: str
    reference: str
    oil: str
    tbp: tuple[tuple[float, float], ...]     # (cumulative %, atmospheric-equivalent degC)
    sg_feed: float                            # at 15.5 degC
    charge_L: float
    D_mm: float
    H_pack_m: float
    n_stages: float                           # theoretical stages by calibration, pot included
    heater_max_w: float
    holdup_pct: float                         # % of the charge (see module docstring)
    packing: str
    cuts: tuple[CutRecord, ...]
    residue_label: str
    residue_yield_pct: float                  # includes handling and cold-trap losses
    residue_yield_sd: float
    focus: int                                # index of the cut the app should set as "the" target
    note: str = ""

    @property
    def charge_kg(self) -> float:
        """Charge in kg from the volume and the 15.5 degC density (an approximation)."""
        return self.charge_L * self.sg_feed

    @property
    def hetp_m(self) -> float:
        """HETP that reproduces the measured stage count: H / (N - 1), the pot being one stage."""
        return self.H_pack_m / (self.n_stages - 1.0)


# --------------------------------------------------------------------------
# The Zeb et al. (2025) cases
# --------------------------------------------------------------------------

_PCT = (0.0, 5.0, 10.0, 30.0, 50.0, 70.0, 90.0, 95.0, 100.0)             # SI Table S1(a)
_TBP_PP = tuple(zip(_PCT, (17.4, 48.2, 82.4, 123.9, 223.7, 323.8, 463.5, 497.9, 558.7)))
_TBP_HDPE = tuple(zip(_PCT, (59.5, 95.2, 120.1, 206.7, 298.1, 369.6, 438.8, 458.3, 528.1)))

_PP_CUTS = (
    # label     lo     hi    p       R    heat  Tcond  yield  sd    purity
    CutRecord("C5-C8",   None, 122.0, 1013.2, 5.0, 0.5, -20.0, 12.73, 0.32, 90.20),
    CutRecord("C9",      122.0, 159.0, 1013.2, 5.0, 0.8, 20.0, 17.44, 0.50, 76.83),
    CutRecord("C10-C12", 159.0, 190.0, 10.0, 2.0, 0.5, 20.0, 5.73, 0.56, 78.95),
    CutRecord("C13-C14", 190.0, 230.0, 10.0, 2.0, 0.5, 30.0, 4.29, 0.19, 89.06),
    CutRecord("C15-C16", 230.0, 251.0, 10.0, 2.0, 0.8, 30.0, 8.33, 0.15, 87.14),
    CutRecord("C17-C18", 251.0, 279.0, 10.0, 2.0, 0.8, 30.0, 4.65, 0.47, 70.37),
    CutRecord("C19-C24", 279.0, 351.0, 10.0, 2.0, 1.0, 80.0, 12.74, 0.54, 67.51),
)

_HDPE_CUTS = (
    CutRecord("C5-C7",   None, 100.0, 1013.2, 5.0, 0.5, -20.0, 5.90, 0.29, 67.11),
    CutRecord("C8-C10",  100.0, 180.0, 1013.2, 5.0, 0.8, 20.0, 13.98, 0.54, 88.14),
    CutRecord("C11-C13", 180.0, 240.0, 10.0, 2.0, 0.5, 30.0, 13.04, 0.26, 85.67),
    CutRecord("C14-C16", 240.0, 289.0, 10.0, 2.0, 0.8, 30.0, 13.66, 0.49, 83.41),
    CutRecord("C17-C19", 289.0, 330.0, 10.0, 2.0, 0.8, 80.0, 13.04, 0.51, 74.96),
    CutRecord("C20-C22", 330.0, 369.0, 10.0, 2.0, 1.0, 80.0, 11.18, 0.51, 54.77),
)

_MONTZ = "Montz-Pak B1-350 structured packing (not modelled: measured HETP and hold-up used)"

CASES: dict[str, LiteratureCase] = {
    "zeb2025_hdpe": LiteratureCase(
        key="zeb2025_hdpe", title="Zeb 2025: HDPE pyrolysis oil, batch fractionation",
        reference="Zeb et al., Fuel 379 (2025) 133055, Table 1, SI Tables S1, S9",
        oil="HDPE pyrolysis oil", tbp=_TBP_HDPE, sg_feed=0.80, charge_L=4.0,
        D_mm=50.0, H_pack_m=1.35, n_stages=10.0, heater_max_w=1200.0, holdup_pct=6.0,
        packing=_MONTZ, cuts=_HDPE_CUTS, residue_label=">C22 (incl. losses)",
        residue_yield_pct=29.19, residue_yield_sd=0.75, focus=3,
        note="Atmospheric stage up to 180 degC, then 10 mbar. Target of the paper: C13-C16."),
    "zeb2025_pp": LiteratureCase(
        key="zeb2025_pp", title="Zeb 2025: PP pyrolysis oil, batch fractionation",
        reference="Zeb et al., Fuel 379 (2025) 133055, Table 1, SI Tables S1, S9",
        oil="PP pyrolysis oil", tbp=_TBP_PP, sg_feed=0.79, charge_L=3.5,
        D_mm=50.0, H_pack_m=1.35, n_stages=10.0, heater_max_w=1200.0, holdup_pct=6.0,
        packing=_MONTZ, cuts=_PP_CUTS, residue_label=">C24 (incl. losses)",
        residue_yield_pct=34.09, residue_yield_sd=0.39, focus=1,
        note="Atmospheric stage up to 159 degC, then 10 mbar. The first cut (below 122 degC) is much smaller "
             "than the boiling curve implies; the paper's own Aspen model also misses it."),
}


def build_feed(case: LiteratureCase, n_cuts: int = 30) -> FeedCharacterisation:
    """Characterised feed of the case (boiling curve read as cumulative mass %, density as measured)."""
    return characterise_feed(TBPCurve.from_points(case.tbp), n_cuts=n_cuts, sg_feed=case.sg_feed)


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseRow:
    """Model against experiment for one cut (or the residue)."""

    label: str
    window: str                  # atmospheric-equivalent window, text
    p_mbar: float | None
    yield_sim: float             # % of the charge
    yield_exp: float
    yield_sd: float
    purity_sim: float | None     # None for the residue
    purity_exp: float | None
    stop_reason: str


@dataclass(frozen=True)
class CaseResult:
    """A replayed case: one row per cut plus the residue, and the paper's error measures."""

    case: LiteratureCase
    rows: tuple[CaseRow, ...]
    mre_yield: float             # mean relative error of the yields, residue included
    tic_yield: float             # Theil's inequality coefficient of the yields
    mre_purity: float            # cuts only (the residue has no purity)
    tic_purity: float
    holdup_kg: float
    N_total: float
    hetp_m: float


def error_metrics(sim, exp) -> tuple[float, float]:
    """Mean relative error and Theil's inequality coefficient, as defined in the paper's SI.

    MRE = mean(|calc - meas| / meas);  TIC = sqrt(sum (calc - meas)^2) / (sqrt(sum calc^2) + sqrt(sum meas^2)).
    """
    s, e = np.asarray(sim, dtype=float), np.asarray(exp, dtype=float)
    mre = float(np.mean(np.abs(s - e) / e))
    tic = float(np.sqrt(np.sum((s - e) ** 2)) / (np.sqrt(np.sum(s ** 2)) + np.sqrt(np.sum(e ** 2))))
    return mre, tic


def _window(rec: CutRecord) -> str:
    """Atmospheric-equivalent window as text; the first cut has no lower limit."""
    if rec.T_lo_c is None:
        return f"<{rec.T_hi_c:.0f} \u00b0C"
    return f"{rec.T_lo_c:.0f}\u2013{rec.T_hi_c:.0f} \u00b0C"


# --------------------------------------------------------------------------
# The runner
# --------------------------------------------------------------------------

def simulate_case(
    case: LiteratureCase,
    feed: FeedCharacterisation,
    geom: ColumnGeometry,
    hetp_m: float | None = None,
    efficiency: float = 0.70,
    holdup_kg: float | None = None,
    thermal: ThermalModel = ThermalModel(),
    hold_model: HoldupModel = HoldupModel(),
    hyd_model: HydraulicsModel = HydraulicsModel(),
) -> CaseResult:
    """Replay the experiment cut by cut and compare it with the measured yields and purities.

    Parameters
    ----------
    case, feed : the experiment and its characterised feed (``build_feed(case)``, or your own).
    geom       : column geometry; only the packed height is used here, because HETP and
                 hold-up are given and the pressure drop is switched off.
    hetp_m     : HETP [m]; default the case's measured ``H / (N - 1)``.
    efficiency : fraction of the heater power that boils liquid (ASSUMPTION, not in the paper).
    holdup_kg  : fixed liquid hold-up on the packing [kg]; default ``holdup_pct`` of the charge.
    """
    hetp = case.hetp_m if hetp_m is None else hetp_m
    hold_kg = case.holdup_pct / 100.0 * case.charge_kg if holdup_kg is None else holdup_kg
    settings = SimSettings(include_pressure_drop=False)     # measured, and the bed is not one the model describes

    charge_mol = None                                        # None = fresh feed for the first cut
    m_run = case.charge_kg
    run_thermal = thermal
    rows: list[CaseRow] = []
    last = None
    for rec in case.cuts:
        spec = BatchSpec(m_feed_kg=m_run, p_top_mbar=rec.p_mbar, R=rec.R, q_heater_w=rec.heat_fraction * case.heater_max_w,
                         cut_edges_c=(rec.T_hi_c,), efficiency=efficiency, T_condenser_c=rec.T_condenser_c,
                         first_cut_lo_c=rec.T_lo_c)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # light ends below the coolant, heavy-fraction notices
            res = simulate_batch(feed, geom, spec, hetp_m=hetp, thermal=run_thermal, settings=settings,
                                 hold_model=hold_model, hyd_model=hyd_model, charge_mol=charge_mol,
                                 holdup_kg_fixed=hold_kg)
        cut = res.cuts[0]
        rows.append(CaseRow(label=rec.label, window=_window(rec), p_mbar=rec.p_mbar,
                            yield_sim=100.0 * cut.mass_kg / case.charge_kg, yield_exp=rec.yield_pct,
                            yield_sd=rec.yield_sd, purity_sim=100.0 * cut.purity if not math.isnan(cut.purity) else math.nan,
                            purity_exp=rec.purity_pct, stop_reason=res.stop_reason))
        # the next cut starts from what is left; the flask is as hot as this one finished
        charge_mol = res.residue_mol
        m_run = float(np.dot(charge_mol, feed.mw)) / 1000.0
        run_thermal = replace(thermal, T_ambient_c=float(res.T_pot_c[-1]) if len(res.T_pot_c) else thermal.T_ambient_c)
        last = res

    residue_pct = 100.0 * m_run / case.charge_kg
    rows.append(CaseRow(label=case.residue_label, window="residue", p_mbar=None, yield_sim=residue_pct,
                        yield_exp=case.residue_yield_pct, yield_sd=case.residue_yield_sd, purity_sim=None,
                        purity_exp=None, stop_reason="-"))
    mre_y, tic_y = error_metrics([r.yield_sim for r in rows], [r.yield_exp for r in rows])
    cuts_only = [r for r in rows if r.purity_exp is not None]
    mre_p, tic_p = error_metrics([r.purity_sim for r in cuts_only], [r.purity_exp for r in cuts_only])
    return CaseResult(case=case, rows=tuple(rows), mre_yield=mre_y, tic_yield=tic_y, mre_purity=mre_p,
                      tic_purity=tic_p, holdup_kg=hold_kg, N_total=last.N_total, hetp_m=hetp)


# --------------------------------------------------------------------------
# Demo / smoke test:  python -m fdc.literature
# --------------------------------------------------------------------------

if __name__ == "__main__":
    from .packing import PackingSpec, column_geometry

    warnings.simplefilter("ignore")
    for case in CASES.values():
        feed = build_feed(case)
        # stand-in bed: only its height matters here (HETP and hold-up are the measured values)
        geom = column_geometry(PackingSpec("glass_beads", 5.0), D_mm=case.D_mm, H_pack_m=case.H_pack_m)
        out = simulate_case(case, feed, geom)
        print(f"\n{case.title}\n  charge {case.charge_kg:.2f} kg, {out.N_total:.0f} stages (HETP {out.hetp_m * 1000:.0f} mm), "
              f"hold-up {out.holdup_kg * 1000:.0f} g, heater efficiency 0.70")
        print(f"  {'cut':<19}{'window':>12}{'yield sim':>10}{'exp':>8}{'+-sd':>6}{'purity sim':>12}{'exp':>7}  stop")
        for r in out.rows:
            ps = f"{r.purity_sim:12.1f}" if r.purity_sim is not None else f"{'-':>12}"
            pe = f"{r.purity_exp:7.1f}" if r.purity_exp is not None else f"{'-':>7}"
            print(f"  {r.label:<19}{r.window:>12}{r.yield_sim:10.1f}{r.yield_exp:8.1f}{r.yield_sd:6.2f}{ps}{pe}  {r.stop_reason}")
        print(f"  yields: MRE {out.mre_yield:.0%}, TIC {out.tic_yield:.3f}  |  purities: MRE {out.mre_purity:.0%}, TIC {out.tic_purity:.3f}"
              "   (paper's Aspen D2887 model, yields: MRE 8 %/18 %, TIC 0.05/0.06 for HDPE/PP)")
