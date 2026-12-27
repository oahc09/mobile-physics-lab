---
name: mobile-physics-gym
description: Tune and regress mobile-physics-cpp interactive themes (theme_schema JSON) and physics_gym scenes with a numeric + visual dual-verification loop. Use when adjusting theme configs, checking physics regressions, or comparing before/after simulation results via the physics_gym doctor / inspect / run / report / guard subcommands.
---

# Mobile Physics Gym — Agent Tuning Loop

Treat a theme as an editable, executable configuration (`theme_schema` JSON) and verify every change with **hard numeric metrics plus a 5-frame contact sheet**. Never accept a change on visual impression alone, and never accept one on numbers alone when the contact sheet shows bodies escaping, overlapping UI avoidance zones, or never settling.

Binary: `<build>/physics_gym` (for example `build/physics_gym`). Legacy flags (`--list`, `--config`, `--stdin`, `--out`, `--compact`, `--render`, `--csv`) are unchanged.

## Step 0 — doctor (always first)

```bash
physics_gym doctor --json [--out-dir <dir>] [--repo <repo root>]
```

- Exit 0 and `"status": "ok"` means the gym self-check, `theme_schema`, and `samples/themes/*.json` are available.
- Non-zero exit: read `missing[]` and fix or report it. Do **not** silently fall back to another tool or skip verification.

## Step 1 — inspect (audit before tuning)

```bash
physics_gym inspect --theme samples/themes/lockscreen_badges.json --out audit.json
physics_gym inspect --scene theme_rigid2d [--config cfg.json]
```

- Check `audit.schema_valid`, `audit.errors`, `audit.warnings` (initial overlaps, out-of-bounds bodies, avoidance overlap at start, degenerate sleep/sensor settings).
- If the audit fails, repair the configuration first. Do not tune parameters on top of an invalid initial state.
- Note world bounds, gravity, avoidance regions, per-body shape/AABB/mass/restitution/friction, sleep thresholds, sensor settings and springs before proposing edits.

## Step 2 — run (numeric + visual check)

```bash
physics_gym run --theme <theme.json> --out-dir runs/before [--frames 5] [--strict]
physics_gym run --scene <name> --out-dir runs/scene
physics_gym run --config <gym_or_theme.json> --out-dir runs/x
```

Outputs `metrics.json`, `contact_sheet.png` (5 frames by default) and `trajectory.csv`.

- Exit codes: 0 = ran, 1 = invalid/unreadable config, 2 = NaN/Inf, out-of-bounds, or (`--strict`) acceptance failed.
- Hard metrics: `passed`, `score`, `max_penetration_m`, `time_to_sleep_s`, `wake_frames`, `out_of_bounds`, `avoidance_overlaps`, `avoidance_overlaps_final`, stretch where the scene reports it, `finite`, `deterministic`, `stable`.
- Open `contact_sheet.png` and check: bodies stay inside the screen border, settle by the last frame (grey-blue = sleeping), and do not remain inside red avoidance/static regions.

## Step 3 — change one thing, rerun, report

```bash
physics_gym report --before runs/before --after runs/after --out runs/report.html
```

- The HTML is self-contained: metrics diff table with deltas and improved/regressed status, plus Before/After contact sheets embedded as base64 (a stacked `before_vs_after.png` is written next to it).
- Verdict: `PASS_IMPROVED`, `PASS_UNCHANGED`, `REGRESSED`, `FAILED`.

## Guardrails (closed loop)

```bash
physics_gym guard --theme <baseline.json> --candidates <dir_of_candidate_json> --out-dir runs/guard [--max-iters 5]
```

- **Audit first**: the baseline is inspected before any candidate; an invalid baseline stops with exit 3.
- **Max iterations**: default 5 candidate evaluations (`--max-iters`).
- **Early stop**: stops as soon as the best config passes all hard metrics.
- **Anti-regression rollback**: a candidate that turns a pass into a fail, lowers the score, or adds violations is rejected and the previous best is kept; every decision is logged in `history.json` / `runs.jsonl`.
- Final accepted config: `final/best_config.json`; baseline vs final comparison: `report.html`.
- When driving the loop manually, apply the same rules: keep the best-so-far config, roll back regressions, and stop at 5 iterations or on full pass.

## Done when

- `doctor` is ok, `inspect` audit passes, the final `run` passes hard metrics (or the budget is exhausted and the best-so-far is reported), and `report.html` shows the verdict with both contact sheets.
