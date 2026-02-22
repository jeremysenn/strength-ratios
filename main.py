from __future__ import annotations

from typing import Dict, Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from collections import deque

app = FastAPI()

# ---------------------------------------------------------------------------
# Exercise definitions
# ---------------------------------------------------------------------------
EXERCISES = {
    # Cluster A anchored on Back Squat
    "back_squat":               {"name": "Back Squat",               "rx": "1RM"},
    "front_squat":              {"name": "Front Squat",              "rx": "1RM"},
    "cyclist_squat":            {"name": "Cyclist Squat",            "rx": "1RM"},
    "clean_grip_deadlift":      {"name": "Clean Grip Deadlift",      "rx": "1RM"},
    "rack_deadlift_above_knee": {"name": "Rack Deadlift Above Knee", "rx": "1RM"},
    "power_snatch":             {"name": "Power Snatch",             "rx": "1RM"},
    "power_clean":              {"name": "Power Clean",              "rx": "1RM"},
    "clean_pull":               {"name": "Clean Pull",               "rx": "1RM"},
    "snatch_pull":              {"name": "Snatch Pull",              "rx": "1RM"},
    "clean_and_jerk":           {"name": "Clean & Jerk",             "rx": "1RM"},
    "full_snatch":              {"name": "Full Snatch",              "rx": "1RM"},
    "leg_curl":                 {"name": "Life Fitness Leg Curl",    "rx": "8RM"},
    "peterson_step_up":         {"name": "Peterson Step-up",         "rx": "8RM"},
    "triple_jumpers_step_up":   {"name": "Triple Jumpers Step-up",   "rx": "8RM"},
    "close_grip_bench":         {"name": "Close Grip Bench Press",   "rx": "1RM"},
    "standing_goodmorning":     {"name": "Standing Goodmorning",     "rx": "1RM"},
    "seated_goodmorning":       {"name": "Seated Goodmorning",       "rx": "1RM"},
    # Cluster B anchored on Bench Press
    "bench_press":              {"name": "Bench Press",              "rx": "1RM"},
    "dips":                     {"name": "Dips",                     "rx": "1RM",  "bw_inclusive": True},
    "incline_press_45":         {"name": "45-Degree Incline Press",  "rx": "1RM"},
    "db_flat_press":            {"name": "Dumbbell Flat Press",      "rx": "1RM"},
    "barbell_ohp":              {"name": "Barbell Overhead Press",   "rx": "1RM"},
    "behind_neck_press":        {"name": "Behind Neck Press",        "rx": "1RM"},
    "db_1arm_press_8rm":        {"name": "DB 1-Arm Standing Press",  "rx": "8RM", "per_side": True},
    "db_1arm_press_6rm":        {"name": "DB 1-Arm Standing Press",  "rx": "6RM", "per_side": True},
    "neutral_chinup":           {"name": "Neutral-grip Chin-up",     "rx": "1RM",  "bw_inclusive": True},
    "supinated_chinup":         {"name": "Supinated Chin-up",        "rx": "1RM",  "bw_inclusive": True},
    "pullup":                   {"name": "Pull-up",                  "rx": "1RM",  "bw_inclusive": True},
    "scott_curl":               {"name": "Scott Barbell Curl",       "rx": "1RM"},
    "lying_triceps_ext":        {"name": "Lying Triceps Extension",  "rx": "8RM"},
    "ez_reverse_curl":          {"name": "EZ Bar Reverse Curl",      "rx": "1RM"},
    "db_external_rotation":     {"name": "DB External Rotation",     "rx": "8RM", "per_side": True},
    "trap_3_raise":             {"name": "Trap 3 Raise",             "rx": "8RM", "per_side": True},
    # Deadlift
    "deadlift":                 {"name": "Deadlift",                 "rx": "1RM"},
}

# ---------------------------------------------------------------------------
# Ratio clusters  — edges: (from_id, to_id, multiplier)
# meaning: optimal(to_id) = optimal(from_id) * multiplier
# ---------------------------------------------------------------------------
RATIO_EDGES = [
    # Cluster A — Back Squat anchor
    ("back_squat", "front_squat",              0.85),
    ("back_squat", "cyclist_squat",            0.90),
    ("back_squat", "clean_grip_deadlift",      1.25),
    ("back_squat", "rack_deadlift_above_knee", 1.80),
    ("back_squat", "power_snatch",             0.51),
    ("back_squat", "power_clean",              0.66),
    ("back_squat", "clean_pull",               0.83),
    ("back_squat", "snatch_pull",              0.64),
    ("back_squat", "full_snatch",              0.66),
    ("back_squat", "peterson_step_up",         0.46),
    ("back_squat", "triple_jumpers_step_up",   0.30),
    ("back_squat", "close_grip_bench",         0.66),
    ("back_squat", "standing_goodmorning",     0.66),
    ("back_squat", "seated_goodmorning",       0.33),
    # Clean & Jerk = 95% of Front Squat
    ("front_squat", "clean_and_jerk",          0.95),

    # Cluster B — Bench Press anchor
    ("bench_press", "dips",                    1.17),
    ("bench_press", "incline_press_45",        0.91),
    ("bench_press", "db_flat_press",           0.90),
    ("bench_press", "barbell_ohp",             0.72),
    ("bench_press", "behind_neck_press",       0.66),
    ("bench_press", "db_1arm_press_8rm",       0.29),
    ("bench_press", "db_1arm_press_6rm",       0.30),
    ("bench_press", "neutral_chinup",          1.02),
    ("bench_press", "supinated_chinup",        0.87),
    ("bench_press", "pullup",                  0.85),
    ("bench_press", "scott_curl",              0.46),
    ("bench_press", "lying_triceps_ext",       0.40),
    ("bench_press", "ez_reverse_curl",         0.30),
    ("bench_press", "db_external_rotation",    0.098),
    ("bench_press", "trap_3_raise",            0.102),

    # Deadlift cluster
    ("deadlift", "back_squat",                 1.0 / 1.15),
]

# Cross-cluster checks (Clusters C & D) — used for diagnostics, not BFS edges
# Cluster C: Power Clean should equal Bench Press
# Cluster D: Front Squat * 0.85 = Incline Press; Front Squat * 0.85 = Power Clean

# ---------------------------------------------------------------------------
# Build adjacency list (bidirectional so BFS can go either way)
# ---------------------------------------------------------------------------
def build_graph():
    graph = {}  # {id: [(neighbor_id, multiplier_to_neighbor), ...]}
    for src, dst, mult in RATIO_EDGES:
        graph.setdefault(src, []).append((dst, mult))
        graph.setdefault(dst, []).append((src, 1.0 / mult))
    return graph

GRAPH = build_graph()

# ---------------------------------------------------------------------------
# BFS propagation — dual-anchor approach
#
# The Excel uses Back Squat as the Cluster A anchor and Bench Press as the
# Cluster B anchor.  These clusters are intentionally disconnected in the
# BFS graph.  From all entered values we find the canonical BS and BP,
# then propagate each cluster from its anchor.
# ---------------------------------------------------------------------------

def _find_canonical(graph, known, root_id):
    """From entered values, find the canonical value for root_id.
    Uses the entered value with fewest hops to root_id."""
    best_val = None
    best_hops = float('inf')
    for src, src_val in known.items():
        vals = {src: (src_val, 0)}
        queue = deque([src])
        found = False
        while queue and not found:
            cur = queue.popleft()
            cur_val, cur_hops = vals[cur]
            if cur == root_id and cur_hops < best_hops:
                best_val = cur_val
                best_hops = cur_hops
                found = True
                break
            for nbr, mult in graph.get(cur, []):
                if nbr not in vals:
                    vals[nbr] = (cur_val * mult, cur_hops + 1)
                    queue.append(nbr)
    return best_val


def _bfs_from(graph, root_id, root_val):
    """Single-source BFS from root_id with root_val."""
    result = {root_id: root_val}
    queue = deque([root_id])
    while queue:
        cur = queue.popleft()
        for nbr, mult in graph.get(cur, []):
            if nbr not in result:
                result[nbr] = result[cur] * mult
                queue.append(nbr)
    return result


def traverse(graph, known):
    """Compute optimal values using canonical anchors for each cluster."""
    result = {}

    # Cluster A: anchor on back_squat
    bs_val = _find_canonical(graph, known, "back_squat")
    if bs_val is not None:
        result.update(_bfs_from(graph, "back_squat", bs_val))

    # Cluster B: anchor on bench_press (entered value preferred)
    bp_val = known.get("bench_press")
    if bp_val is None:
        # Try to derive from Cluster A: bench_press not in Cluster A graph,
        # so check if close_grip_bench was computed (same ratio as BP in some setups)
        bp_val = _find_canonical(graph, known, "bench_press")
    if bp_val is not None:
        cluster_b = _bfs_from(graph, "bench_press", bp_val)
        # Only add Cluster B results for exercises not already set by Cluster A,
        # EXCEPT bench_press itself which Cluster B owns
        for eid, val in cluster_b.items():
            if eid not in result or eid == "bench_press":
                result[eid] = val

    return result

# ---------------------------------------------------------------------------
# Leg Curl special computation
# ---------------------------------------------------------------------------
def compute_leg_curl(front_squat_optimal):
    """Leg Curl 8RM (lbs) = Front Squat 1RM * 0.93 / 2.20462"""
    if front_squat_optimal is None:
        return None
    return (front_squat_optimal * 0.93) / 2.20462

# ---------------------------------------------------------------------------
# Bodyweight-based clusters (F and G) — computed separately
# ---------------------------------------------------------------------------
def compute_bw_clusters(bodyweight):
    """Returns list of result dicts for BW-based exercises."""
    if bodyweight is None or bodyweight <= 0:
        return []
    bw = bodyweight
    results = []

    # Cluster F — BW multiples
    cluster_f = [
        ("close_grip_bench", "Close Grip Bench Press", 1.70, "1RM"),
        ("back_squat",       "Back Squat",             2.20, "1RM"),
        ("front_squat",      "Front Squat",            1.87, "1RM"),
        ("clean_grip_deadlift", "Clean Grip Deadlift", 2.75, "1RM"),
        ("power_clean",      "Power Clean",            1.45, "1RM"),
        ("power_snatch",     "Power Snatch",            1.13, "1RM"),
    ]
    for eid, name, mult, rx in cluster_f:
        results.append({
            "id": eid,
            "name": name,
            "rx": rx,
            "cluster": "F",
            "optimal": round(bw * mult, 2),
            "label": f"{mult}x BW",
        })

    # Cluster G — ATG Standards
    cluster_g = [
        ("poliquin_step_up_std",  "Poliquin Step-up",       0.50, "10RM", "Standard"),
        ("poliquin_step_up_frk",  "Poliquin Step-up",       1.00, "10RM", "Freak"),
        ("split_squat_db_std",    "Split Squat (DB)",       0.50, "5RM",  "Standard"),
        ("split_squat_bb_frk",    "Split Squat (Front BB)", 0.75, "5RM",  "Freak"),
        ("vmo_squat_goblet_std",  "VMO Squat (Goblet DB)",  0.25, "10RM", "Standard"),
        ("vmo_squat_bb_frk",      "VMO Squat (Front BB)",   1.00, "5RM",  "Freak"),
        ("atg_squat_std",         "ATG Squat (BB)",         1.00, "5RM",  "Standard"),
        ("atg_squat_frk",         "ATG Squat (BB)",         1.50, "2RM",  "Freak"),
        ("seated_gm_atg_std",     "Seated Goodmorning",     0.50, "10RM", "Standard"),
        ("seated_gm_atg_frk",     "Seated Goodmorning",     0.75, "10RM", "Freak"),
        ("rdl_std",               "Romanian Deadlift (BB)", 1.00, "10RM", "Standard"),
        ("rdl_frk",               "Romanian Deadlift (BB)", 1.50, "10RM", "Freak"),
        ("pullup_neutral_atg_std","Pull-up Neutral Grip",   1.00, "12RM", "Standard"),
        ("pullup_neutral_atg_frk","Pull-up Neutral Grip",   1.50, "3RM",  "Freak"),
        ("dip_atg_std",           "Dip",                    1.00, "12RM", "Standard"),
        ("dip_atg_frk",           "Dip",                    1.50, "3RM",  "Freak"),
        ("neck_press_std",        "Neck Press",             0.50, "5RM",  "Standard"),
        ("neck_press_frk",        "Neck Press",             1.00, "1RM",  "Freak"),
        ("ext_rotation_atg_std",  "External Rotation",      0.10, "8RM",  "Standard"),
        ("ext_rotation_atg_frk",  "External Rotation",      0.15, "8RM",  "Freak"),
    ]
    for eid, name, mult, rx, tier in cluster_g:
        results.append({
            "id": eid,
            "name": name,
            "rx": rx,
            "cluster": "G",
            "optimal": round(bw * mult, 2),
            "label": f"{tier} ({mult}x BW)",
            "tier": tier,
        })

    return results

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def compute_diagnostics(known, optimal, results):
    diags = []

    # --- Per-lift feedback for every entered lift ---
    for r in results:
        if r["actual"] is None or r["optimal"] is None or r["optimal"] == 0:
            continue
        if r["type"] != "entered":
            continue
        actual = r["actual"]
        opt = r["optimal"]
        delta_pct = (actual - opt) / opt * 100
        name = r["name"]
        unit_label = "lbs" if r["id"] == "leg_curl" else ""  # unit added by caller

        if abs(delta_pct) <= 5:
            diags.append({
                "type": "success",
                "message": f"{name}: On target — within {abs(delta_pct):.1f}% of optimal ({opt})."
            })
        elif delta_pct > 0:
            diags.append({
                "type": "warning",
                "message": f"{name}: {delta_pct:+.1f}% above optimal ({opt}). "
                           f"Relatively strong here — other lifts may need to catch up."
            })
        else:
            diags.append({
                "type": "warning",
                "message": f"{name}: {delta_pct:+.1f}% below optimal ({opt}). "
                           f"Priority area for improvement."
            })

    # --- Special ratio diagnostics ---
    ps_actual = known.get("power_snatch")
    pc_actual = known.get("power_clean")
    bs_actual = known.get("back_squat")

    if ps_actual and pc_actual and pc_actual > 0:
        ratio = ps_actual / pc_actual
        if ratio > 0.78:
            diags.append({
                "type": "warning",
                "message": f"Power Snatch / Power Clean = {ratio:.3f} (target 0.78). "
                           f"Too slow for your strength level — prioritise max strength work."
            })
        elif ratio < 0.78:
            diags.append({
                "type": "warning",
                "message": f"Power Snatch / Power Clean = {ratio:.3f} (target 0.78). "
                           f"Too weak for your speed — prioritise speed/power work."
            })
        else:
            diags.append({
                "type": "success",
                "message": "Power Snatch / Power Clean ratio is perfectly balanced at 0.78."
            })

    if ps_actual and bs_actual and bs_actual > 0:
        ps_pct = ps_actual / bs_actual
        if ps_pct < 0.51:
            diags.append({
                "type": "info",
                "message": f"Power Snatch is {ps_pct:.1%} of Back Squat (target 51-54%). Under-target for power."
            })
        elif ps_pct > 0.54:
            diags.append({
                "type": "info",
                "message": f"Power Snatch is {ps_pct:.1%} of Back Squat (target 51-54%). Squat needs to catch up."
            })

    return diags

# ---------------------------------------------------------------------------
# Status helpers
# ---------------------------------------------------------------------------
def status_color(actual, optimal):
    if optimal == 0:
        return "green"
    pct = abs(actual - optimal) / optimal
    if pct <= 0.05:
        return "green"
    elif pct <= 0.15:
        return "yellow"
    return "red"

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class CalcRequest(BaseModel):
    lifts: Dict[str, float]       # {exercise_id: value}
    bodyweight: Optional[float] = None
    unit: str = "lbs"             # "lbs" or "kg"

@app.post("/calculate")
def calculate(req: CalcRequest):
    # Convert kg inputs to lbs for internal computation
    to_lbs = 2.20462 if req.unit == "kg" else 1.0
    known = {k: v * to_lbs for k, v in req.lifts.items() if v and v > 0}
    bodyweight_lbs = (req.bodyweight * to_lbs) if req.bodyweight else None

    # BFS propagation through ratio graph
    optimal = traverse(GRAPH, known)

    # Leg curl special case
    fs_optimal = optimal.get("front_squat")
    leg_curl_opt = compute_leg_curl(fs_optimal)

    # Build results for ratio-based exercises
    results = []
    all_exercise_ids = set(EXERCISES.keys())
    # Include every exercise reachable
    for eid in all_exercise_ids:
        ex = EXERCISES[eid]
        if eid == "leg_curl":
            opt_val = leg_curl_opt
        else:
            opt_val = optimal.get(eid)

        if opt_val is None:
            continue

        actual = known.get(eid)
        # Convert back for display
        display_opt = opt_val / to_lbs if eid != "leg_curl" else opt_val  # leg curl always lbs
        display_actual = (actual / to_lbs) if actual else None

        delta = None
        delta_pct = None
        color = None
        if actual is not None and opt_val > 0:
            delta = (actual - opt_val) / to_lbs if eid != "leg_curl" else actual - opt_val
            delta_pct = (actual - opt_val) / opt_val
            color = status_color(actual, opt_val)

        note = ""
        if ex.get("bw_inclusive") and bodyweight_lbs and opt_val:
            added = opt_val - bodyweight_lbs
            display_added = added / to_lbs
            note = f"Total load; added weight = {display_added:.1f} {req.unit}"

        if ex.get("per_side"):
            note = "Per dumbbell"

        if eid == "leg_curl":
            note = "Always in lbs (machine weight)"

        results.append({
            "id": eid,
            "name": ex["name"],
            "rx": ex["rx"],
            "type": "entered" if eid in known else "calculated",
            "actual": round(display_actual, 2) if display_actual else None,
            "optimal": round(display_opt, 2),
            "delta": round(delta, 2) if delta is not None else None,
            "delta_pct": round(delta_pct * 100, 1) if delta_pct is not None else None,
            "status": color,
            "note": note,
        })

    # Sort: entered first, then alphabetical
    results.sort(key=lambda r: (0 if r["type"] == "entered" else 1, r["name"], r["rx"]))

    # BW-based clusters
    bw_results = []
    if bodyweight_lbs:
        bw_raw = compute_bw_clusters(bodyweight_lbs)
        for item in bw_raw:
            display_opt = item["optimal"] / to_lbs
            item["optimal"] = round(display_opt, 2)
            bw_results.append(item)

    # Diagnostics
    diagnostics = compute_diagnostics(known, optimal, results)

    # Radar chart data — % of optimal for every exercise with an actual value
    radar = {"labels": [], "values": []}
    for r in sorted(results, key=lambda x: x["name"]):
        if r["actual"] is not None and r["optimal"] and r["optimal"] > 0:
            label = r["name"]
            if r["rx"] != "1RM":
                label += f" ({r['rx']})"
            radar["labels"].append(label)
            radar["values"].append(round(r["actual"] / r["optimal"] * 100, 1))

    return {
        "results": results,
        "bw_results": bw_results,
        "diagnostics": diagnostics,
        "radar": radar,
    }

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse("static/index.html")
