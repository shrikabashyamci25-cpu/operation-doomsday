# OPERATION DOOMSDAY — Avengers Protocol: The Last Sanctuary

An ML threat map, computer-vision survivor detection and an autonomous Iron Legion drone swarm work together to get survivors to safety, sharing rescue resources fairly.

## Folder structure

```
operation-doomsday/
├── robotics/   Drone swarm simulation, A* pathfinding, Flask server and live viewer
├── ml/         Disaster-zone classifier that produces the threat map
├── cv/         Survivor detection from images and video
└── ui/         Front-end assets
```

## Tech tracks

- **AI/ML:** a random-forest classifier rates every grid zone as safe, unstable or collapsing.
- **Computer Vision:** finds survivors in aerial footage and passes their positions to the swarm.
- **Robotics & Automation:** Iron Legion drones assign targets, plan risk-aware routes, and replan when the city changes.

## How to run

```bash
pip install -r requirements.txt
cd robotics
python app.py
```

Then open http://127.0.0.1:5000 in your browser. The Multiverse Command UI runs on the same server at http://127.0.0.1:5000/ui/ (button in the top-right of the viewer), with its live API; `python ui/app.py` (port 5055) still works on its own.

## Team

| Name | Role | GitHub |
|------|------|--------|
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |

## Round 3 — Zero Hour Adaptation

**Twist:** the primary sanctuary, Wakanda, collapses. Its people must be relocated to the remaining shelters, which have limited capacity and supplies. All three modules share the shelter list in `shared/sanctuaries.json`. Each module still works on its own: if another module's output files are missing, it generates its own data and logs that it did.

| Module | What changed |
|--------|--------------|
| `ml/` | `sanctuary_collapse.py`: `collapse_zone()` marks the sanctuary and the 2 cells around it collapsing, and the next 2 cells out unstable. A new shelter-suitability random forest (86.5% test accuracy) rates each remaining shelter. `predict_after_collapse()` writes `risk_map_after_collapse.json` and `sanctuary_suitability.json`. The ML API gains `POST /collapse`. |
| `cv/` | `zero_hour.py`: counts people at the collapsed sanctuary using the teammate's YOLO detector (or a labelled SIMULATED FEED when there are no images). Writes `displaced_population.json` (groups at the collapse edge, about 20% critical) and `shelter_density.json` (overcrowding check). The recon app gains `GET /displaced`. |
| `robotics/` | Shelters with capacity and supplies. `crisis_sanctuary_collapse()`: relocates people within capacity (critical first, then shortest safe route, ranked by ML suitability), re-routes drones, pools supplies (plus 30% salvaged from the lost sanctuary, medical to critical people first, everyone guaranteed at least 50% of their food and energy), reports unmet needs, and compares Before, No adaptation and Adapted. New endpoints: `POST /zero_hour`, `GET /comparison`, `GET /resources`, and crisis type `sanctuary_collapse`. |

**Run**

```bash
python run_zero_hour.py      # ML -> CV -> robotics; prints the comparison table, saves outputs/zero_hour_comparison.png
cd robotics && python app.py # open http://127.0.0.1:5000 and click "▶ RUN ZERO HOUR DEMO"
```

Result at the demo seed (35 people):

| | Before | No adaptation | Adapted |
|---|---|---|---|
| Safely sheltered | 35 | 22 | 35 |
| People in danger | 0 | 7 | 0 |
| Critical medical coverage | 100% | 70% | 100% |
