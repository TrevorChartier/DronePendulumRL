"""Render the point and figure-eight comparison PDF from fresh per-run CSV files."""
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


ROOT = Path("planners/runs/combined")
MODELS = {"simple": "SimpleModel", "advanced": "AdvancedModel", "advanced2": "AdvancedModel2"}
PLANNERS = {"shooting": "Random shooting", "beam": "Beam search", "cem": "CEM", "mppi": "MPPI"}


def load(name, key, ids):
    with (ROOT / name).open() as stream:
        rows = list(csv.DictReader(stream))
    counts = Counter((r["model"], r["planner"], int(r[key])) for r in rows)
    planners = list(PLANNERS)
    if any(r["planner"] == "mutation" for r in rows):
        planners.append("mutation")
    expected = {(m, p, i) for m in MODELS for p in planners for i in ids}
    if set(counts) != expected or max(counts.values()) != 1:
        raise ValueError(f"Incomplete or duplicate runs in {name}")
    return rows


def page(pdf, title, intro, headings, rows, notes, page_no):
    fig = plt.figure(figsize=(11, 8.5), facecolor="white")
    fig.text(.06,.91,title,size=24,weight="bold",color="#183a48")
    fig.text(.06,.84,intro,size=11,linespacing=1.45)
    ax = fig.add_axes([.055,.295,.89,.49])
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headings, cellLoc="center", bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(9.8)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor("#245369")
            cell.set_text_props(color="white",weight="bold")
        else:
            cell.set_facecolor("#eaf1f4" if (row-1)//(len(rows)//len(MODELS)) % 2 == 0 else "#f5f7f8")
    fig.text(.06,.245,notes,size=10.5,va="top",linespacing=1.55)
    fig.text(.06,.045,"DronePendulumRL  /  mbrl",size=9,color="#476675")
    fig.text(.93,.045,str(page_no),size=9,color="#476675")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    point = load("point.csv", "case", range(1,201))
    tracking = load("tracking.csv", "seed", range(10))
    planners = PLANNERS.copy()
    if {r["planner"] for r in point} != {r["planner"] for r in tracking}:
        raise ValueError("Point and tracking results cover different planners.")
    if any(r["planner"] == "mutation" for r in point):
        planners["mutation"] = "Individual mutation"
    point_table, track_table = [], []
    for m,model in MODELS.items():
        for p,planner in planners.items():
            runs = [r for r in point if r["model"]==m and r["planner"]==p]
            times = [float(r["first_entry_s"]) for r in runs if r["first_entry_s"]]
            capped = (sum(times)+(200-len(times))*8)/200
            failures = Counter(r["outcome"] for r in runs)
            point_table.append([model,planner,len(times),f"{capped:.2f}",
                                sum(bool(r["settling_s"]) for r in runs),
                                failures["floor_contact"],failures["invalid_state"]])
            runs = [r for r in tracking if r["model"]==m and r["planner"]==p]
            complete = [r for r in runs if r["outcome"]=="time_limit"]
            assert all(abs(float(r["end_s"])-15)<1e-6 for r in complete)
            errors = [float(r["rmse_m"]) for r in complete]
            failures = Counter(r["outcome"] for r in runs)
            track_table.append([model,planner,len(complete),f"{np.mean(errors):.3f}" if errors else "—",
                                f"{np.std(errors, ddof=1):.3f}" if len(errors)>1 else "—",
                                failures["floor_contact"],failures["invalid_state"]])
    with PdfPages("Planner_Evaluation.pdf",metadata={"Title":"Point hold and figure-eight tracking"}) as pdf:
        page(pdf,"Point hold",f"{len(point):,} MuJoCo episodes  •  200 matched starts per combination  •  8 s per case\n"
             "Each startingConfigs case used its initial position as the target and its prescribed first command.",
             ["Model","Planner","Entered / 200","Capped mean\nentry (s)","In bounds\nat 8 s","Floor\ncontacts","Simulation\nfailures"],
             point_table,"Entry requires all three position errors below 0.1 m and both tilts and both joint angles below 5°\n"
             "simultaneously. The mean charges 8 s for each miss. The endpoint column counts runs inside all bounds\n"
             "when the horizon ends. Point settings were selected on ten independent starts before evaluation.\n"
             "Case source: startingConfigs at e96d10f. All runs used the bounded-prefix MLP checkpoints.",1)
        page(pdf,"Figure-eight tracking",f"{len(tracking):,} MuJoCo episodes  •  10 paired planner seeds (0–9) per combination  •  15 s requested\n"
             "Rian’s horizontal figure-eight starts at rest at the spawn point, with a 5 s period and 2 s ramp.",
             ["Model","Planner","Completed / 10","Mean position\nRMSE (m)","SD across\nseeds (m)","Floor\ncontacts","Simulation\nfailures"],
             track_table,"Each completed run contributes its RMS Euclidean position error at 0.1 s intervals. Mean and sample SD\n"
             "use completed runs only. Read accuracy alongside completion count. A dash indicates insufficient data.\n"
             "Path width is 1 m and height is 0.5 m. Planner settings match the point evaluation; tuning budgets vary.\n"
             "All seeds share the same rest state and reference; only the planner sampling seed changes.",2)
    for row in track_table:
        print(row)


if __name__ == "__main__":
    main()
