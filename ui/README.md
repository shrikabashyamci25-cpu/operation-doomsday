# Operation Doomsday
## Run the integrated demo

Run from the repository's ui folder. Use Python 3.11 or 3.12. On Windows, double-click Start.bat for cached detections or Start-Live.bat for YOLO on CPU. First-time setup requires internet. Open http://127.0.0.1:5055 after Flask starts. No other servers are required.

On macOS/Linux or Windows with an activated virtual environment, install and start with

    python -m pip install -r requirements.txt
    python -m pip install ultralytics==8.4.249
    python app.py

The second line is optional for cached mode. In the downloadable four-frame package, weights are included in the computer vision folder. In a full repository checkout, put the official Ultralytics yolov8n.pt file there for offline live scans. Original weights at https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt . Ultralytics source at https://github.com/ultralytics/ultralytics/tree/v8.4.249 . See the included AGPL license.

## Show the judges

1. Enable audio or skip the transmission. Assume command, select Earth-838 and initiate orbital scan.
2. Analyse reality stability. Click a cell, then open Model intelligence for the held-out confusion matrix and feature importance.
3. Deploy Redwing. Inspect the aerial photo, click a box to see its confidence and cell, or switch images. Run YOLO live in Flask for fresh predictions. Cached predictions are identified. A frame without detections requires selecting another image.
4. Deploy Iron Legion. Pause or use the timeline to inspect any tick. Drones follow A* paths and score targets by urgency divided by distance plus one.
5. At the first checkpoint, simulate Haven collapse. Six or more arrivals trigger the checkpoint for these images, sometimes more in the same tick. A timeout also allows a crisis if targets are unreachable.
6. Choose a policy and expand the priority breakdown. Activate revised routes. Red dashed paths fade as new reservations replace the old orders. Compare the unmet demand by origin and revisit another policy from the same checkpoint.
7. Review actual simulation arrivals. The 25 detections on the default cached image plus 16 existing residents produce 41 simulation participants. The three branches place 26, 22 and 30 on the tested setup.

## Scope and assumptions

- This fictional exercise uses real photographs as simulated sectors. They do not establish that a disaster occurred, that these people are survivors or that the photos were taken in Manhattan. Person-only YOLO detections may include errors. No injury classifier or custom training is used. Coordinates are normalized image centres projected into 20 columns and 15 rows, not GPS locations. The four quadrants are the allocation origins.
- Flask imports the existing inference, aiml and robotics modules directly. It computes the seeded approach and three alternative trajectories on each scan, returning JSON for the animation. Play, skip and seek change playback, not physics. The hosted and offline HTML versions replay exported trajectories. For the full repository the image menu lists cached keys with matching files on disk. No image is uploaded.
- The Random Forest trains on 4,000 synthetic examples with 1,000 held out. Tick predictions are memoized by index for fair branch comparisons. Time increment 0.4, feature noise 0.009 and spread 0.003 represent shorter steps than the original standalone predictor. The grid displays quantized feature values. The simulator pins open gates and the staging point to safe and forces the failed sanctuary to collapsing. Collapsing destinations are excluded. Participants in blocked cells move to nearby open staging cells as a simulation assumption.
- Haven has 48 places and 16 existing residents. Its actual arrivals rejoin the queue on collapse. Inbound passengers stage at their drones’ locations. The initial drone capacity is two. After the collapse, each trip carries one person plus a complete kit. Drone speeds are two and three cells per tick respectively. The mission coordinator uses the existing swarm and A* with an additional reservation scheduler after collapse. Four drones are simulated.
- Each safe placement requires one bed, one meal, one local power unit, one medical pack and one unit of transfer energy. Each populated origin first receives one complete placement if feasible. Remaining quotas use population times mean severity times (1 + assumed injury ratio) times policy bias, divided by one plus current quota. A blocked route may prevent delivery of a quota. All demand outside actual arrivals stays unmet. Network deficits overlap. The alternate policies spend 0, 14 or 6 units of a 36-unit reserve on Meridian's shield. World stability outcomes are scenario assumptions. The displayed rescue counts are computed from deliveries.
- Run python verify.py and python test_api.py --live for tests. Static export uses python app.py --export PATH_TO_STATIC_FOLDER with a copy of dist there. The downloadable package includes four real images and cached entries for those frames. To integrate with the full project, copy only ui into the repo root alongside aiml, robotics and computer vision. Keep the full repository predictions file.
