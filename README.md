# Augmented Reality for Drivers: live backend

The server of our final year project. Four cameras (front, back, left, right) send pictures to this
server **one frame at a time**. The server checks the newest frame of every camera with the AI, works
out distance and danger, and sends each picture with its boxes and warnings to the driver's apps.
The apps (React, Next.js, React Native, Flutter) are separate projects; they only need the address of
this server.

**Group members:** Zain ul Abideen (2023-Arid-3763), M. Bilawal Pervaiz (2023-Arid-3763),
Alishba Naseer (2023-Arid-3611), M. Bilal (2023-Arid-3761)

## How a frame travels

```
camera (phone or backup video) --JPEG--> /ws/camera/{position} --> newest-frame slot (one per camera, never a queue)
                                                                     |                     |
                                          forwarded at once to apps  |                     | inference thread: decode,
                                                                     v                     v YOLO, tracking, distance, rules
apps <--- /ws/viewer: the same JPEG + "overlay" JSON (boxes 0..1, distance, level) + "warning_state"
```

- The video is never re-encoded on the server. The apps draw the boxes themselves.
- Each camera sends what it needs (setting `camera_stream`): front 30 frames a second at 960x540 (far
  boards readable), back 15, sides 12 at 640x360. The boxes still move smoothly at 30 fps.
- Detection per second (settings): front 20, back 10, left 8, right 8. Measured on the GTX 1070 on
  the charger with four cameras: front 17, back 10, sides 7.5.
- Old frames are dropped, so the delay never grows. On weak Wi-Fi the phone sends fewer frames and
  lower quality by itself, and goes back up when the Wi-Fi is fine.

## Where the frames come from

1. **Phone, live** - open `https://<laptop>:8443/camera/live.html` on a phone, pick a position and
   press **Phone camera**. Browsers give the camera (and the motion sensors) only on HTTPS, so start the
   server with `run_server.bat https`. A phone can also send a video from its gallery (**Video file**),
   which works on plain `http://<laptop>:8000/camera/live.html` too.
2. **Backup videos, live** - with no phone, the laptop plays `videos/backup/<camera>.mp4` as that camera,
   frame by frame in real time, through exactly the same path as a phone. They start by themselves
   (setting `backup_on_start`) and can be changed on `http://<laptop>:8000/camera`. When a phone connects
   on a position, it replaces that video.

## Run it (Windows)

Double-click `run_server.bat`. The first start installs Python packages into `.venv` (PyTorch with CUDA
12.6 if there is an NVIDIA card, else the CPU build) and downloads the sign board reading models
(about 300 MB). Later starts take a few seconds. Needs Python 3.12.

```
run_server.bat          http, port 8000
run_server.bat https    https, port 8443 (phone camera and motion sensors)
```

In the apps type `<laptop-ip>:8000`. Keep the laptop on its charger: on battery detection is 3-5x slower.

## What the AI does

| Part | File | What |
| --- | --- | --- |
| Vehicles, people, traffic lights, stop signs | `server/app/core/detector.py` | YOLOv8n (COCO) |
| Potholes, speed breakers, road signs | `server/app/core/road_objects.py` | our own fine-tuned YOLOv8n (`weights/road_objects.pt`) |
| Lane lines (lane change check) | `server/app/core/road.py`, `lanes.py` | TwinLiteNet, front camera, 4 times a second |
| Sign boards, English and Urdu | `server/app/core/ocr.py` | EasyOCR, own thread |
| Same object from picture to picture | `tracker.py`, `smoother.py` | ByteTrack idea, boxes moved at 30 fps |
| Distance | `distance.py` | real height x focal length / box height (flat things: from the horizon) |
| Danger level and warning text | `warnings.py` | rules, every number is a setting |
| Traffic light colour | `lights.py` | bright red / yellow / green pixels |
| Night | `night.py` | brighter copy (CLAHE + gamma) only for the AI |
| Accidents | `incidents.py`, `recorder.py` | hard jolt in the front picture or phone sensors; last 90 s of every camera saved |

## Make the distance right for your phone

Every phone camera sees a slightly different angle. Stand a car (or a person) at a measured distance
in front of the camera, for example 10 m, and call:

```
curl -X POST http://localhost:8000/api/calibrate/distance -H "Content-Type: application/json" -d "{\"camera\": \"front\", \"real_distance_m\": 10, \"apply\": true}"
```

The server measures that object's box and sets the camera angle (`hfov_deg`) so it reads 10 m. Do it at
5, 10 and 20 m and keep the middle value.

## Accidents

A hard jolt in the front picture is an incident. When the front phone also sends its motion sensors
(HTTPS page), the picture and the phone must both feel the jolt within 1 second, so a knock on the
phone holder or a shaky picture alone is not saved; a crash-sized jolt is saved at once.

## API

Full contract: [docs/protocol.md](docs/protocol.md). Interactive list: `http://<laptop>:8000/docs`.

- `ws://<laptop>:8000/ws/camera/{front|back|left|right}` - a camera sends `hello`, then binary JPEG frames
- `ws://<laptop>:8000/ws/viewer` - an app gets `welcome`, frames, `overlay`, `warning_state`, `stats`, `incident`
- `GET /api/health`, `GET /api/status`, `GET/PATCH /api/settings`, `GET /api/settings/advanced`
- `GET/POST/DELETE /api/incidents...` - saved incidents with one video per camera
- `GET /api/sources/videos`, `GET/POST/DELETE /api/sources/files` - backup videos as live cameras
- `PUT /api/videos/upload?name=clip.mp4&camera=back` - add a video, then play it as a camera
- `POST /api/calibrate/distance` - set the camera angle from an object at a measured distance

## Tests

```
.venv\Scripts\python.exe -m pytest server
```

## Credits

YOLOv8 by Ultralytics (AGPL-3.0). TwinLiteNet (MIT, `docs/licenses/TWINLITENET_LICENSE.txt`). Our
`road_objects.pt` was trained on free CC BY 4.0 datasets (`docs/licenses/`). EasyOCR (Apache-2.0).
