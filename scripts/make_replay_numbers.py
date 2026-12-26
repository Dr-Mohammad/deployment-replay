#!/usr/bin/env python3
"""Numbers and table rows of the replay paper, read only from ``results/replay/``.

Writes ``paper/jbi_v2/numbers.json``: ``values`` holds LaTeX-ready strings by dotted key,
``tables`` the rows of the supplementary and result tables, ``sources`` the file each group
of keys comes from. The manuscript cites them as ``{{key}}``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "replay"
OUT = ROOT / "paper" / "jbi_v2" / "numbers.json"

LOOKS = {"50/0": "k0", "100/50": "k50", "200/150": "k150"}
CRITERION = 0.88
METHODS = {
    "replay": "Replay",
    "replay_constant": "Replay, constant forecast",
    "whole_constant": "Whole hospitals, constant",
    "whole_case_mix": "Whole hospitals, case mix",
    "random_effects": "Random effects",
    "local": "Local outcomes only",
}
PATHS = {"path": "Path", "bonferroni": "Bonferroni", "replay_reused": "One-look bound, reused"}
TASKS = {"death": "Death", "long_stay": "Long stay"}
MODELS = {"lightgbm": "LightGBM", "logistic_regression": "Logistic"}
LOSSES = {"brier": "Brier", "log": "Log", "decision": "Decision"}
SCENARIOS = {
    "normal": "Normal shifts",
    "outliers": "Outlying hospitals",
    "size": "Shift grows with size",
    "drift": "Drift over time",
    "small_network": "60 hospitals",
    "new_differs": "New hospital differs",
}
POSTHOC = {"replay": "Replay", "random_effects": "Random effects",
           "wrapped": "Random effects inside replay"}
REGIONS = {"north": "North", "west_centre": "West-centre", "centre": "Centre", "south": "South"}


def fixed(value: float, digits: int = 3) -> str:
    """A number with a true minus sign; a rounded zero carries no sign."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def pct(value: float, digits: int = 1) -> str:
    return fixed(100 * value, digits)


def interval(pair: list[float], digits: int = 3, scale: float = 1.0) -> str:
    return f"{fixed(scale * pair[0], digits)} to {fixed(scale * pair[1], digits)}"


def row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def count_values(count: dict, before: dict) -> dict[str, str]:
    q1, q2, q3 = count["stream_size_quartiles"]
    out = {
        "admissions": f"{count['n_admissions_cohort']:,}",
        "streams": f"{count['n_admissions_streams']:,}",
        "codes": f"{count['n_facility_codes']:,}",
        "train": str(count["n_hospitals_train"]),
        "certificate": str(count["n_hospitals_certificate"]),
        "size_q1": f"{q1:,.0f}", "size_q2": f"{q2:,.0f}", "size_q3": f"{q3:,.0f}",
        "eligible_100": str(count["hospitals_with_enough_admissions"]["100"]),
        "eligible_200": str(count["hospitals_with_enough_admissions"]["200"]),
        "train_before_fix": str(before["n_hospitals_train"]),
        "no_region_before_fix": str(before["certificate_hospitals_by_region"]["unknown"]),
    }
    return {f"count.{k}": v for k, v in out.items()}


def primary_values(res: dict) -> dict[str, str]:
    task, model, loss, horizon = res["primary_cell"]
    cell = next(c for c in res["cells"] if (c["task"], c["model"], c["loss"], c["horizon"])
                == (task, model, loss, horizon))
    out = {}
    for key, m in cell["metrics"].items():
        method, look = key.split("|")
        slug = f"{method}.{LOOKS.get(look, look)}"
        out[f"{slug}.cov"] = fixed(m["coverage"])
        out[f"{slug}.bound"] = fixed(m["mean_bound"], 4)
        ci = res["primary_intervals"][key]
        out[f"{slug}.cov_ci"] = interval(ci["coverage"])
        out[f"{slug}.bound_ci"] = interval(ci["mean_bound"], 4)
    for look, slug in LOOKS.items():
        out[f"target.{slug}"] = fixed(cell["mean_target"][look], 4)
    m, target = cell["metrics"], cell["mean_target"]
    replay = {k: m[f"replay|{k}"]["mean_bound"] for k in LOOKS}
    out["bound_over_target.k0"] = fixed(replay["50/0"] / target["50/0"], 1)
    out["bound_drop_pct.k150"] = pct(1 - replay["200/150"] / replay["50/0"])
    hyp = res["hypotheses"]
    out["h1.gain"] = fixed(hyp["H1"]["minus_whole_constant"]["estimate"])
    out["h1.gain_ci"] = interval(hyp["H1"]["minus_whole_constant"]["ci"])
    tighter = hyp["H2"]["relative_to_bonferroni"]
    out["h2.tighter_pct"] = pct(-tighter["estimate"])
    out["h2.tighter_ci"] = interval([-tighter["ci"][1], -tighter["ci"][0]], 1, 100)
    for name in ("random_effects", "local"):
        diff = hyp["H3"][f"minus_{name}"]
        out[f"h3.{name}"] = fixed(diff["estimate"])
        out[f"h3.{name}_ci"] = interval(diff["ci"])
    if [hyp[h]["supported"] for h in ("H1", "H2", "H3")] != [True, True, False]:
        raise ValueError("the text describes H1 and H2 as supported and H3 as not met")
    out["n_boot"] = f"{res['n_bootstrap']:,}"
    return {f"main.{k}": v for k, v in out.items()}


def grid_values(cells: list[dict]) -> dict[str, str]:
    """Range over all task, model, loss and horizon cells."""
    out = {"n": str(len(cells))}

    def cov(method: str, look: str) -> list[float]:
        return [c["metrics"][f"{method}|{look}"]["coverage"] for c in cells]

    def ratios(a: str, b: str) -> list[float]:
        return [c["metrics"][a]["mean_bound"] / c["metrics"][b]["mean_bound"] - 1 for c in cells]

    for method in METHODS:
        looks = [k for k in LOOKS if not (method == "local" and k == "50/0")]
        every = [v for k in looks for v in cov(method, k)]
        out[f"{method}.min"], out[f"{method}.max"] = fixed(min(every)), fixed(max(every))
        for k in looks:
            out[f"{method}.{LOOKS[k]}.met"] = str(sum(v >= CRITERION for v in cov(method, k)))
            if method != "replay":
                rel = ratios(f"{method}|{k}", f"replay|{k}")
                out[f"{method}.{LOOKS[k]}.rel_pct"] = pct(median(rel))
    for method in PATHS:
        every = cov(method, "all")
        out[f"{method}.min"], out[f"{method}.max"] = fixed(min(every)), fixed(max(every))
    tighter = [-r for r in ratios("path|all", "bonferroni|all")]
    drop = [-r for r in ratios("replay|200/150", "replay|50/0")]
    for name, values in (("path_tighter", tighter), ("drop", drop)):
        out[f"{name}.min_pct"], out[f"{name}.max_pct"] = pct(min(values)), pct(max(values))
        out[f"{name}.median_pct"] = pct(median(values))
    return {f"grid.{k}": v for k, v in out.items()}


def group_values(res: dict) -> dict[str, str]:
    out = {}
    for name, thirds in res["by_group"].items():
        for j, third in enumerate(thirds, start=1):
            out[f"{name}.t{j}"] = fixed(third["coverage"])
    for region, v in res["held_out_regions"].items():
        out[f"{region}.n"] = str(v["n_hospitals"])
        for method in ("replay", "whole_constant", "random_effects"):
            out[f"{region}.{method}"] = fixed(v[method])
    return {f"group.{k}": v for k, v in out.items()}


def model_values(models: dict) -> dict[str, str]:
    out = {}
    for key, m in models.items():
        out[f"{key}.auroc"], out[f"{key}.brier"] = fixed(m["auroc"]), fixed(m["brier"], 4)
        out[f"{key}.event_pct"], out[f"{key}.risk_pct"] = pct(m["event_rate"]), pct(m["mean_risk"])
        out[f"{key}.n"] = f"{m['n']:,}"
        out[f"{key}.no_skill"] = fixed(m["event_rate"] * (1 - m["event_rate"]), 4)
    return {f"model.{k}": v for k, v in out.items()}


def simulation_lookup(sim: dict) -> dict[tuple, dict]:
    return {(r["scenario"], r["loss"], r["horizon"], r["method"], r["look"]): r
            for r in sim["rows"]}


def simulation_values(sim: dict) -> dict[str, str]:
    at = simulation_lookup(sim)
    out = {"replicates": str(sim["replicates"])}
    exchangeable = [s for s in SCENARIOS if s != "new_differs"]
    replay = [r["coverage"] for r in sim["rows"]
              if r["method"] == "replay" and r["scenario"] in exchangeable]
    out["replay.min"], out["replay.max"] = fixed(min(replay)), fixed(max(replay))
    path = [r["coverage"] for r in sim["rows"]
            if r["method"] == "path" and r["look"] == "all" and r["scenario"] in exchangeable]
    out["path.min"], out["path.max"] = fixed(min(path)), fixed(max(path))
    whole = [r["coverage"] for r in sim["rows"] if r["scenario"] in exchangeable
             and r["method"] in ("whole_constant", "whole_case_mix") and r["loss"] == "brier"]
    out["whole.min"] = fixed(min(whole))
    out["drift.re.k350"] = fixed(at["drift", "brier", 100, "random_effects", "400/350"]["coverage"])
    out["drift.local.k350"] = fixed(at["drift", "brier", 100, "local", "400/350"]["coverage"])
    out["drift.replay.k350"] = fixed(at["drift", "brier", 100, "replay", "400/350"]["coverage"])
    out["drift.re.k350.m500"] = fixed(
        at["drift", "brier", 500, "random_effects", "400/350"]["coverage"])
    for look, slug in (("50/0", "k0"), ("400/350", "k350")):
        out[f"differs.{slug}"] = fixed(at["new_differs", "brier", 100, "replay", look]["coverage"])
    out["differs.local.k350"] = fixed(
        at["new_differs", "brier", 100, "local", "400/350"]["coverage"])
    normal = [at["normal", "brier", 100, m, "50/0"]["mean_bound"]
              for m in ("replay", "random_effects")]
    out["normal.re_rel_pct"] = pct(1 - normal[1] / normal[0])
    if at["small_network", "brier", 100, "bonferroni", "all"]["share_infinite"] != 1:
        raise ValueError("the text says the union bound is infinite with 60 hospitals")
    return {f"sim.{k}": v for k, v in out.items()}


def development_values(dev: dict) -> dict[str, str]:
    cell = next(c for c in dev["cells"] if (c["model"], c["loss"], c["horizon"])
                == ("lightgbm", "brier", 100))
    m = cell["metrics"]
    out = {"n": f"{cell['n_hospitals']:,}"}
    for method in ("replay", "random_effects", "whole_constant"):
        for look, slug in LOOKS.items():
            out[f"{method}.{slug}"] = fixed(m[f"{method}|{look}"]["coverage"])
    out["path"] = fixed(m["path|all"]["coverage"])
    return {f"dev.{k}": v for k, v in out.items()}


def posthoc_values(post: dict) -> dict[str, str]:
    """The post hoc run: random effects inside replay, volume groups, delay and sex."""
    if post["check"]["largest_difference_from_registered_output"] > 1e-9:
        raise ValueError("the post hoc run did not reproduce the registered results")
    out = {"n_boot": str(post["n_bootstrap"]),
           "volume.cut1": f"{post['volume_thirds'][0]:,.0f}",
           "volume.cut2": f"{post['volume_thirds'][1]:,.0f}"}
    for name, cells in posthoc_cells(post).items():
        out[f"{name}.n"] = str(len(cells))
        for method in POSTHOC:
            cov = [c["looks"][k][method]["all"]["coverage"] for c in cells for k in LOOKS]
            out[f"{name}.{method}.min"] = fixed(min(cov))
            out[f"{name}.{method}.max"] = fixed(max(cov))
            out[f"{name}.{method}.k150.met"] = str(sum(
                c["looks"]["200/150"][method]["all"]["coverage"] >= CRITERION for c in cells))
        rel = [abs(median(c["looks"][k]["wrapped"]["all"]["mean_bound"]
                          / c["looks"][k]["replay"]["all"]["mean_bound"] - 1 for c in cells))
               for k in LOOKS]
        out[f"{name}.wrapped.rel_pct"] = pct(max(rel))
    sim = [r["coverage"] for r in post["simulation"]
           if r["method"] == "wrapped" and r["scenario"] != "new_differs"]
    out["sim.wrapped.min"], out["sim.wrapped.max"] = fixed(min(sim)), fixed(max(sim))
    for look, slug in LOOKS.items():
        entry = post["analyses"]["volume"][look]
        for method in ("replay", "by_volume"):
            for g in ("all", "volume_1", "volume_2", "volume_3", "stream_3"):
                out[f"{method}.{g}.{slug}"] = fixed(entry[method][g]["coverage"])
                out[f"{method}.{g}.{slug}.bound"] = fixed(entry[method][g]["mean_bound"], 3)
        for sex in post["sex"]:
            m = post["analyses"][f"sex_{sex}"][look]["replay"]["all"]
            out[f"{sex}.{slug}"], out[f"{sex}.{slug}.bound"] = (
                fixed(m["coverage"]), fixed(m["mean_bound"], 3))
        seen = look.split("/")[0]
        for task in TASKS:
            entry = post["analyses"][f"delay_{task}"][seen]
            out[f"known.{slug}"] = fixed(entry["known_outcomes"][1], 0)
            for method in POSTHOC:
                out[f"{task}.{method}.{slug}"] = fixed(entry[method]["all"]["coverage"])
    for sex, v in post["sex"].items():
        out[f"{sex}.n"] = str(v["n_hospitals"])
        out[f"{sex}.event_pct"] = pct(v["model"]["event_rate"])
        out[f"{sex}.auroc"] = fixed(v["model"]["auroc"])
        out[f"{sex}.brier"] = fixed(v["model"]["brier"], 4)
    return {f"post.{k}": v for k, v in out.items()}


def posthoc_cells(post: dict) -> dict[str, list[dict]]:
    brazil = [c for c in post["wrapped_cells"] if c["task"] == "brazil_2021"]
    return {"mexico": [c for c in post["wrapped_cells"] if c["task"] in TASKS], "brazil": brazil}


def posthoc_tables(post: dict) -> dict[str, list[str]]:
    analyses = post["analyses"]

    def shown(entry: dict) -> str:
        return f"{fixed(entry['coverage'])} ({fixed(entry['mean_bound'], 3)})"

    def lowest(cells: list[dict], method: str, look: str) -> str:
        cov = [c["looks"][look][method]["all"]["coverage"] for c in cells]
        return f"{fixed(min(cov))} to {fixed(max(cov))}"

    def block(title: str, entries: list[tuple[str, dict]]) -> list[str]:
        """A heading row and one row per method; ``entries`` maps look to its result."""
        return [rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{title}}}}} \\", *(
            row(rf"\quad {label}", *(shown(e) for e in by_look)) for label, by_look in entries)]

    main = []
    for task, label in (("death", "death"), ("long_stay", "long stay")):
        by_seen = [analyses[f"delay_{task}"][k.split("/")[0]] for k in LOOKS]
        main += block(f"Outcomes known only after discharge: {label}",
                      [(name, [e[m]["all"] for e in by_seen]) for m, name in POSTHOC.items()])
        main.append(r"\addlinespace[2pt]")
    by_look = [analyses["volume"][k] for k in LOOKS]
    main += block("Largest third of hospitals by admissions in 2023: death",
                  [("Replay", [e["replay"]["volume_3"] for e in by_look]),
                   ("Replay, calibrated by volume", [e["by_volume"]["volume_3"] for e in by_look])])
    out = {"post_main": main}
    out["post_wrapped"] = [
        row(place if i == 0 else "", look, *(v for m in POSTHOC for v in (
            lowest(cells, m, look),
            str(sum(c["looks"][look][m]["all"]["coverage"] >= CRITERION for c in cells)))))
        for name, place in (("mexico", "Mexico (36)"), ("brazil", "Brazil 2021 (18)"))
        for cells in [posthoc_cells(post)[name]] for i, look in enumerate(LOOKS)]
    at = {(r["scenario"], r["method"], r["look"]): r for r in post["simulation"]}
    out["post_simulation"] = [
        row(label if look == "50/0" else "", look, *(
            f"{fixed(at[s, m, look]['coverage'])} ({fixed(at[s, m, look]['mean_bound'])})"
            for m in POSTHOC))
        for s, label in SCENARIOS.items() for look in ("50/0", "100/50", "200/150", "400/350")]
    names = {"wrapped": "No delay, death", "delay_death": "Delay, death",
             "delay_long_stay": "Delay, long stay"}
    out["post_intervals"] = [
        row(title if i == j == 0 else "", look.split("/")[0] if j == 0 else "", label,
            fixed(entry[m]["all"]["coverage"]), interval(entry["ci"][m]["all"]["coverage"]),
            "--" if m == "replay" else interval(entry["ci"][m]["all"]["coverage_minus_replay"]),
            fixed(entry[m]["all"]["mean_bound"], 4))
        for name, title in names.items() for i, (look, entry) in enumerate(analyses[name].items())
        for j, (m, label) in enumerate(POSTHOC.items())]
    groups = {"all": "All hospitals"} | {
        f"{g}_{j}": f"{label}: {size} third" for g, label in (
            ("volume", "2023"), ("stream", "2024--2025"))
        for j, size in ((1, "smallest"), (2, "middle"), (3, "largest"))}
    out["post_volume"] = [
        row(label if j == 0 else "", look, *(v for m in ("replay", "by_volume") for v in (
            fixed(e[m][g]["coverage"]), interval(e["ci"][m][g]["coverage"]),
            fixed(e[m][g]["mean_bound"], 4))))
        for g, label in groups.items() for j, (look, e) in enumerate(analyses["volume"].items())]
    out["post_sex"] = [
        row(sex.capitalize(), f"{v['model']['n']:,}", pct(v["model"]["event_rate"]),
            fixed(v["model"]["auroc"]), fixed(v["model"]["brier"], 4), str(v["n_hospitals"]),
            *(shown(analyses[f"sex_{sex}"][k]["replay"]["all"]) for k in LOOKS))
        for sex, v in post["sex"].items()]
    return out


def cell_name(c: dict) -> list[str]:
    return [TASKS[c["task"]], MODELS[c["model"]], LOSSES[c["loss"]], str(c["horizon"])]


def tables(res: dict, sim: dict, dev: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    main = next(c for c in res["cells"] if [c["task"], c["model"], c["loss"], c["horizon"]]
                == res["primary_cell"])["metrics"]

    def pair(key: str) -> list[str]:
        if key not in main:
            return ["--", "--"]
        return [fixed(main[key]["coverage"]), fixed(main[key]["mean_bound"], 4)]

    out["primary"] = [row(label, *(v for k in LOOKS for v in pair(f"{m}|{k}")))
                      for m, label in METHODS.items()]
    out["primary_path"] = [
        row(label, rf"\multicolumn{{6}}{{l}}{{{pair(f'{m}|all')[0]} at all three looks; "
                   rf"mean bound {pair(f'{m}|all')[1]}}}")
        for m, label in PATHS.items()]
    intervals = []
    for key, ci in res["primary_intervals"].items():
        method, look = key.split("|")
        intervals.append(row({**METHODS, **PATHS}[method], look, pair(key)[0],
                             interval(ci["coverage"]), pair(key)[1],
                             interval(ci["mean_bound"], 4)))
    out["primary_intervals"] = intervals
    for look, slug in LOOKS.items():
        shown = [m for m in METHODS if not (m == "local" and look == "50/0")]
        out[f"grid_{slug}"] = [
            row(*cell_name(c), fixed(c["mean_target"][look], 4), *(
                f"{fixed(c['metrics'][f'{m}|{look}']['coverage'])} "
                f"({fixed(c['metrics'][f'{m}|{look}']['mean_bound'], 3)})" for m in shown))
            for c in res["cells"]]
    out["grid_path"] = [
        row(*cell_name(c), *(v for m in PATHS for v in (
            fixed(c["metrics"][f"{m}|all"]["coverage"]),
            fixed(c["metrics"][f"{m}|all"]["mean_bound"], 4)))) for c in res["cells"]]
    out["models"] = [
        row(TASKS[t], MODELS[m], f"{v['n']:,}", pct(v["event_rate"]), pct(v["mean_risk"]),
            fixed(v["auroc"]), fixed(v["brier"], 4),
            fixed(v["event_rate"] * (1 - v["event_rate"]), 4))
        for t in TASKS for m in MODELS for v in [res["models"][model_key(res, t, m)]]]
    at = simulation_lookup(sim)
    shown = ("replay", "whole_constant", "whole_case_mix", "random_effects", "local")
    out["simulation"] = [
        row(label if look == "50/0" else "", look, *(
            fixed(at[s, "brier", 100, m, look]["coverage"])
            if (s, "brier", 100, m, look) in at else "--" for m in shown))
        for s, label in SCENARIOS.items() for look in ("50/0", "100/50", "200/150", "400/350")]
    out["simulation_path"] = [
        row(label, *(fixed(at[s, "brier", h, "path", "all"]["coverage"])
                     for h in (50, 100, 200, 500)),
            *("infinite" if at[s, "brier", h, "bonferroni", "all"]["share_infinite"] == 1 else pct(
                1 - at[s, "brier", h, "path", "all"]["mean_bound"]
                / at[s, "brier", h, "bonferroni", "all"]["mean_bound"])
              for h in (50, 100, 200, 500)))
        for s, label in SCENARIOS.items()]
    out["development"] = [
        row(MODELS[c["model"]], c["loss"].split("_")[0].capitalize(), str(c["horizon"]),
            f"{c['n_hospitals']:,}", *(fixed(c["metrics"][f"{m}|{k}"]["coverage"])
                                       for m in ("replay", "whole_constant", "random_effects")
                                       for k in ("50/0", "200/150")),
            fixed(c["metrics"]["path|all"]["coverage"]),
            pct(1 - c["metrics"]["path|all"]["mean_bound"]
                / c["metrics"]["bonferroni|all"]["mean_bound"]))
        for c in dev["cells"]]
    return out


def model_key(res: dict, task: str, model: str) -> str:
    """The models block is keyed by task and model in one string."""
    return next(k for k in res["models"] if k.startswith(task) and k.endswith(model))


def build() -> dict:
    res, sim = load("saeh_confirmatory.json"), load("simulation.json")
    dev = load("development_sivep2021.json")
    post = load("posthoc.json")
    count, before = load("saeh_counts.json"), load("saeh_counts_before_fix.json")
    keyed = {model_key(res, t, m): f"{t}.{m}" for t in TASKS for m in MODELS}
    models = {keyed[k]: v for k, v in res["models"].items()}
    values = {**count_values(count, before), **primary_values(res), **grid_values(res["cells"]),
              **group_values(res), **model_values(models), **simulation_values(sim),
              **development_values(dev), **posthoc_values(post)}
    return {
        "sources": {
            "count": "results/replay/saeh_counts.json, saeh_counts_before_fix.json",
            "main, grid, group, model": "results/replay/saeh_confirmatory.json",
            "sim": "results/replay/simulation.json",
            "dev": "results/replay/development_sivep2021.json",
            "post": "results/replay/posthoc.json",
        },
        "values": values,
        "tables": tables(res, sim, dev) | posthoc_tables(post),
    }


def main() -> int:
    payload = build()
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} with {len(payload['values'])} values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
