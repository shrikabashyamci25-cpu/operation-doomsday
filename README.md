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

Then open http://127.0.0.1:5000 in your browser.

## Team

| Name | Role | GitHub |
|------|------|--------|
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |
| _Name_ | _Role_ | _@handle_ |
