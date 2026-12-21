# Packed Distillation Column for WPPO Fractionation

A design and simulation toolkit for a **lab-scale packed fractional distillation column** that splits waste plastic pyrolysis oil (WPPO) into boiling-range cuts. It takes a boiling-point curve and a target cut, and answers the questions that come before building or running the column: how tall, how wide, which packing, which pressure, what reflux, how much of the cut you will actually collect, and whether the column will flood.

It comes as a tested Python engine (`fdc/`) and an interactive Streamlit app (`app/`) with a live process schematic and a run log that can write to a Google Sheet.

![Process schematic](assets/fdc_schematic.svg)

> **Status.** The models are literature correlations assembled into one consistent engine and checked against reference compounds. They have **not yet been calibrated against your own column**. Use the numbers as design estimates and see [How far to trust it](#how-far-to-trust-it).

---

## Why this exists

WPPO is a wide-boiling mixture of hundreds of hydrocarbons, so it cannot be treated as one component. Fractionating it in a packed column raises design questions that interact:

- Vacuum lowers temperatures (less thermal cracking) and raises relative volatility, but thins the vapour, so a column that works at atmospheric pressure can flood at the same heater power under vacuum.
- Small packing gives a short bed but floods early; large packing needs a taller bed.
- A sharper cut needs more stages or more reflux, and more reflux means a longer run.
- The liquid held on the packing is lost to recovery, which matters a lot for small charges.

This project puts those interactions in one model so you can explore them before running anything.

## What it can do

| Capability | What you give | What you get |
|---|---|---|
| **Rating** | A column (diameter, packed height, packing) and an operating point | Stages provided, HETP, % of flooding, pressure drop, liquid hold-up, reflux needed |
| **Batch simulation** | The same, plus a charge and cut limits | Cut masses, purity, recovery, batch time, pot and head temperature history, thermal exposure |
| **Design** | A target cut, pressure, heater power and packing | Diameter and packed height, verified by simulating the designed column |
| **What-if sweeps** | Packing sizes or pressures | Diameter, height and stages across the sweep |
| **Run logging** | Any run, optionally with bench measurements | A 67-column record to a local CSV and a Google Sheet |

## How the engine fits together

```mermaid
flowchart LR
  TBP["TBP curve + density"] --> FEED["feed.py<br/>pseudo-components"]
  FEED --> VLE["vle.py<br/>vapour pressure, alpha, head window"]
  FEED --> FLU["fluids.py<br/>density, viscosity, surface tension, latent heat"]
  VLE --> FLU
  VLE --> STG["stages.py<br/>stages needed, R_min"]
  PACK["packing.py<br/>void fraction, mass, column height"] --> HOLD["holdup.py<br/>flows, liquid hold-up"]
  FLU --> HOLD
  HOLD --> HYD["hydraulics.py<br/>pressure drop, flooding"]
  PACK --> HYD
  FLU --> HYD
  PACK --> HETP["hetp.py<br/>HETP, height from stages"]
  FLU --> HETP
  STG --> HETP
  HOLD --> BATCH["batch_pot.py<br/>batch simulation"]
  HYD --> BATCH
  HETP --> BATCH
  VLE --> BATCH
  HETP --> DES["design_mode.py<br/>diameter and height"]
  HYD --> DES
  STG --> DES
  DES --> BATCH
  BATCH --> APP["Streamlit app"]
  DES --> APP
```

| File | Responsibility |
|---|---|
| `fdc/properties/feed.py` | Turns the boiling-point curve into equal-mass pseudo-components (boiling point, specific gravity, molecular weight, mole fractions); calibrates the Watson factor to a measured density; gives the mass and composition of any cut |
| `fdc/properties/vle.py` | Vapour pressure (Kesler-Lee and Lee-Kesler, anchored to the boiling point), boiling points at vacuum, bubble and dew points, relative volatility, the head-temperature window of a cut |
| `fdc/properties/fluids.py` | Liquid and vapour density, liquid and vapour viscosity, surface tension and latent heat of any mixture |
| `fdc/packing.py` | Void fraction (wall effect for beads), surface area, bulk density, packing mass, column height |
| `fdc/holdup.py` | Vapour, reflux and distillate flows from heater power and reflux ratio; static and dynamic liquid hold-up; liquid residence time |
| `fdc/hydraulics.py` | Vapour velocity, F-factor, irrigated-bed pressure drop, flooding point and % of flooding, pot pressure |
| `fdc/stages.py` | Fenske minimum stages, minimum reflux, Gilliland (Molokanov) stages at the chosen reflux, and the inverse |
| `fdc/hetp.py` | HETP from film theory (Onda correlations), and stages-to-height conversions |
| `fdc/batch_pot.py` | Time-stepping batch simulation: pot temperature, stage-by-stage column, receiver switching, hold-up, thermal exposure |
| `fdc/design_mode.py` | Inverse design of diameter and packed height, standard glassware sizes, verification by simulation |
| `app/schematic.py` | Parametric SVG schematic scaled to the column |
| `app/plots.py` | Figures for the app |
| `app/run_log.py` | Run record schema, local buffer, Google Sheets logger |
| `app/streamlit_app.py` | The interface |

## What it is good for: worked examples

All examples use a **placeholder feed curve** (replace it with your own data) and the 150-250 C cut unless stated.

### 1. Size a column for a cut

150-250 C cut, 100 mbar, 100 W heater, 5 mm glass beads, 1 kg charge:

| | Result |
|---|---|
| Stages needed | 19.2 at R = 2.84 (minimum 2.18) |
| HETP | 50 mm |
| Packed height | 0.90 m |
| Diameter | 50 mm (about 69% of flooding) |
| Bed pressure drop | 3.3 mbar (pot at about 103 mbar) |
| Liquid held on the packing | 81 g |
| Simulated run | target 218 g, purity 0.91, recovery 0.80, 131 min |

### 2. Choose the packing size

Smaller beads give a shorter bed, but flood at lower vapour rates so the column must be wider:

| Bead size | Diameter | Packed height | Pressure drop |
|---|---|---|---|
| 3 mm | 80 mm | 0.58 m | 1.4 mbar |
| 5 mm | 50 mm | 0.90 m | 3.3 mbar |
| 8 mm | 80 mm | 1.18 m | 0.4 mbar |

(The 8 mm case is set by the minimum column-to-bead diameter ratio of 8, not by flooding.)

### 3. Understand what vacuum does

| P_top | Diameter | Stages | Packed height |
|---|---|---|---|
| 20 mbar | 100 mm | 16.6 | 0.97 m |
| 100 mbar | 50 mm | 19.2 | 0.90 m |
| 1013 mbar | 40 mm | 25.2 | 0.75 m |

Vacuum cuts the stages needed (relative volatility rises) but widens the column, and the packed height hardly changes because HETP rises with the vapour load. The real trade-off is diameter and pot temperature, not height.

### 4. See what drives the packed height

A 40-180 C cut at 100 mbar, 15 W, 4 mm beads needs 17.8 stages and 0.63 m of packing. Changing one thing at a time:

| Change | Stages | Packed height |
|---|---|---|
| Grey zone 15 C (from 10) | 13.1 | 0.47 m |
| Grey zone 20 C | 11.0 | 0.39 m |
| Key recovery 90% (from 95%) | 13.8 | 0.48 m |
| Reflux R = 4 (from 2.29) | 12.2 | 0.42 m |
| Reflux R = 6 | 10.7 | 0.37 m |
| 3 mm beads | 17.8 | 0.54 m |
| Atmospheric pressure | 23.1 | 0.44 m |
| 20 mbar | 15.6 | 0.76 m |

The separation specification matters more than the packing: how sharp a cut you ask for sets most of the height.

### 5. Predict a run

1 kg charge, 100 mbar, R = 5, 100 W, 5 mm beads, 50 mm x 0.60 m, cuts at 150 and 250 C:

| Cut | Mass | Purity | Recovery |
|---|---|---|---|
| Forerun (40-150 C) | 204 g | 0.97 | 0.87 |
| Target (150-250 C) | 228 g | 0.92 | 0.85 |

Residue 568 g, including 83 g held on the packing; 211 min in total; pot peaks at 217 C. The run also flags that the head sits below a 15 C coolant for part of the forerun, so the lightest vapours would escape to the cold trap.

## The Streamlit app

```
streamlit run app/streamlit_app.py
```

- **Sidebar:** every input (feed, cut and sharpness, operating point, column and packing, calibration constants). Results update as you edit.
- **Overview:** key numbers, a plain verdict on whether the current column can make the cut, and the live schematic.
- **Rating:** simulate the batch and scrub the schematic through time.
- **Design:** solve diameter and packed height, compare packing sizes and pressures, apply a design to the inputs.
- **Plots:** feed curve, vacuum boiling points, stages against reflux, hydraulics against heater power.
- **Run log:** record each run (inputs, outputs, optional bench measurements) to a local CSV and, through a service-account "bot", to a Google Sheet. The `meas_*` columns are meant for what you actually observe, so the log doubles as a calibration dataset.

## Quick start

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Use the engine directly:

```python
from fdc.properties.feed import DEFAULT_WPPO_TBP, TBPCurve, characterise_feed
from fdc.packing import PackingSpec
from fdc.design_mode import design_column

feed = characterise_feed(TBPCurve.from_points(DEFAULT_WPPO_TBP), n_cuts=30, sg_feed=0.80)
d = design_column(feed, PackingSpec("glass_beads", 5.0),
                  p_top_mbar=100, T_lo_c=150, T_hi_c=250, q_heater_w=100, m_feed_kg=1.0)
print(d.D_mm, d.H_pack_m, d.N_total, d.R)          # 50 mm, 0.9 m, 19.2 stages, R 2.84
print(d.verification.target.purity, d.verification.target.recovery)
```

Every module has a runnable demo (run from the repository root), for example `python -m fdc.hetp`, `python -m fdc.batch_pot`, `python -m fdc.design_mode`.

**Google Sheet logging.** Create a Google Cloud service account, enable the Sheets and Drive APIs, share your sheet with the account's e-mail as Editor, and give the app the key through `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`) or by uploading the JSON in the Run log tab. Never commit a key; `.gitignore` already excludes the usual files.

## How far to trust it

**What has been checked**

| Check | Result |
|---|---|
| Vapour pressure of n-decane and n-dodecane against the Antoine equation (100 and 150 C) | Within 3% |
| Vapour pressure at each pseudo-component's boiling point | Exactly 1 atm by construction (error about 1e-16 bar) |
| Liquid density of n-decane and the feed at 60 F | Within 0.6%; feed exact |
| Latent heat at the boiling point (n-decane, n-hexadecane) | Within 1.2% and 0.4% |
| Batch mass balance | Closes to machine precision |
| Doubling the heater power | Halves collection time exactly |
| Shortcut stage count against the stage-by-stage simulation | Shortcut says 13.2 stages; the simulation at that height gives purity 0.93, recovery 0.84 |
| App | Loads and runs through its main paths in Streamlit's headless test harness |

**What has not**

- **Nothing is validated against experiments on your column yet.** Calibrate before relying on the numbers.
- The feed curve in the repository is a **placeholder**. The Watson factor defaults to 12.0 unless you give a measured density; an aromatic-rich oil would be lower.
- **HETP is the least certain output.** Onda's correlations were fitted to packings of about 6 to 50 mm, so 3 to 5 mm beads and steel wool are extrapolations. One measured separation lets you set the HETP multiplier.
- **Flooding** depends on a loading coefficient taken from industrial packings and on the hold-up model.
- Viscosity treats every pseudo-component as a paraffin; olefin or aromatic content will shift it, and heavy-end viscosity is the weakest property (17% low for n-hexadecane at 100 C).
- The batch model is quasi-steady, with constant reflux and no hold-up dynamics; the hold-up is removed from the pot at the start and returned to the residue at the end.
- Thermal-model constants (activation energy, limit temperature, heat capacity, heater efficiency) are typical values, not measurements of WPPO.
- Steel wool results are indicative only.

## Roadmap

- [x] Calculation engine, parametric schematic, Streamlit app, run log
- [ ] `tests/` folder: turn the module checks into automated tests
- [ ] Calibrate HETP multiplier, wetted fraction, flooding coefficient and viscosity against bench runs
- [ ] Import GC / simulated-distillation data to build the boiling-point curve (needs an n-alkane calibration and a total-ion chromatogram)
- [ ] Composition-aware properties from identified compounds (paraffin, olefin, aromatic classes)
- [ ] Bayesian calibration and uncertainty bands, using the logged runs
- [ ] Faster surrogate model so sliders can update live
- [ ] Reflux programmes and hold-up dynamics in the batch model

## Repository layout

```
Packed_Distillation_Column/
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/secrets.toml.example
├── assets/fdc_schematic.svg
├── app/
│   ├── streamlit_app.py     the interface
│   ├── schematic.py         parametric process schematic
│   ├── plots.py             figures
│   └── run_log.py           run records, CSV and Google Sheets logging
└── fdc/
    ├── packing.py   holdup.py   hydraulics.py   stages.py   hetp.py
    ├── batch_pot.py            batch simulation
    ├── design_mode.py          inverse design
    └── properties/
        ├── feed.py   vle.py   fluids.py
```

About 5,400 lines of Python, every module with comments that name its references and assumptions.

## Safety note

Vacuum distillation of hot hydrocarbon oils carries real hazards (glassware implosion, ignition of vapours when air is admitted to a hot system, thermal cracking, hot-surface and burn risks). This tool produces design estimates; it is not a safety assessment, and its outputs are no substitute for a hazard review of your actual apparatus.
