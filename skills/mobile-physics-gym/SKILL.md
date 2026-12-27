---
name: mobile-physics-gym
description: Tune and regress mobile-physics-cpp interactive themes (theme_schema JSON) and physics_gym scenes with a numeric + visual dual-verification loop. Use when adjusting theme configs, checking physics regressions, or comparing before/after simulation results via the physics_gym doctor / inspect / run / report / guard subcommands, and the scene-description loop validate / record / replay / tune / baseline / diff / gate.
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

## Scene-description loop (v2)

Declarative scenes (`mphys.gym.scene/v1`) drive a reproducible loop: validate, record, tune, diff against a baseline, and gate. Examples live in `extensions/gym/examples/`. Every subcommand prints JSON. Exit codes: 0 ok, 1 invalid input or usage, 2 check failed.

### Scene description and validate

```bash
physics_gym validate --scene extensions/gym/examples/scene_rigid_stack.json
physics_gym run --scene extensions/gym/examples/scene_rigid_stack.json --out runs/run.json [--strict] [--keyframe-interval 10]
```

- `run --scene <path.json>` uses this path. `run --scene <builtin_name> --out-dir <dir>` keeps the legacy behaviour.
- Fields: `name`, `type` (`rigid2d` | `cloth` | `softbody` | `fluid` | `gym`), `dt`, `steps`, `seed`, `gravity` (number or vector), `params`, `events`, `thresholds`.
- One layout section per type: `rigid` (`stack`, `pyramid`, `scatter`, `none`, plus optional `bodies`), `cloth` (`curtain`, `sheet`, `drape`), `softbody` (`cube`, `slab`, `beam`), `fluid` (`dam_break`, `pool`, `drop`), `gym` (`{"scene": "<builtin id>"}`, no events).
- Events: `impulse` (`impulse` in m/s), `drag` (`to`, `duration`, `stiffness`), `wind` (`acceleration`, `duration`), `drop` (`position`, `velocity`). `target` is a body id, an index, or `all`; `radius` widens it.
- `thresholds`: `{"max_penetration_m": {"max": 0.08}, "score": {"min": 0.5}}`.
- `validate` lists every schema error with its field path, and on success lists the tunable params and available metrics.

### record and replay

```bash
physics_gym record --scene scene.json --tape runs/tape.json [--inputs events.json] [--keyframe-interval 1]
physics_gym replay --tape runs/tape.json --verify [--tolerance 0]
```

- The tape stores the resolved scene, seed, dt, steps, per-step inputs, FNV-1a hashes of quantized and raw state, and final metrics.
- `--verify` exits 2 on any hash or metric drift. `--tolerance` accepts bounded drift in the frame summaries and metrics. Timing metrics are excluded.

### tune

```bash
physics_gym tune --scene scene.json --search-space space.json --budget 30 --out runs/best.json --trace runs/trace.jsonl
```

- Search space: `params` with `min`/`max` (`int`, `float`, optional `log`) or `values` for choices; `objective` terms (`metric`, `weight`, `scale`, `goal`); `constraints` (`require_stable`, `max_penetration_m`, `max_jitter`, `max_energy_ratio`, `max_step_time_ms`).
- Seeded Latin-hypercube exploration, then coordinate pattern search. Feasible trials always rank above infeasible ones.
- `best.json` holds `best_params`, `best_scene`, `before`, `after` and `metric_delta`. Exit 2 when no trial is feasible.

### baseline and diff

```bash
physics_gym baseline save --scene scene.json --out baseline.json [--keyframe-interval 10]
physics_gym diff --baseline baseline.json --candidate runs/run.json --out runs/diff.json --md runs/diff.md [--thresholds gate.json] [--strict]
```

- `--candidate` accepts a run, a baseline, a tape or a tune result.
- Each metric gets absolute and relative deltas and a status: `IMPROVED`, `UNCHANGED`, `WARN` or `REGRESSED`. `frames` reports mismatched hashes and drift.

### gate

```bash
physics_gym gate --baseline baseline.json --scene candidate.json [--tape tape.json] [--thresholds gate.json] --out runs/gate.json
```

- Hard checks: no NaN/Inf, stable simulation, replay determinism when `--tape` is given, no metric regression past tolerance or absolute `min`/`max` (score, penetration, jitter, energy ratio, `step_time_ms`), and the scene's own thresholds.
- Writes `gate.json` and `gate.md`. `FAIL` exits 2. `guard --baseline ...` is an alias.
- Timing tolerances are loose by default. Set a `max` on `step_time_ms` for a real CPU budget.
