# Driving Assistant protocol v1 (the contract for every client)

Copied from DESIGN.md sections 3.4 and 3.5. If a message format changes, update this file,
`server/app/core/protocol.py`, `clients/shared` and their tests in the same change.

Byte fixtures used by both the Python and the JavaScript tests:

| Case | Hex |
| --- | --- |
| Camera frame: seq 42, capture_ts 1763540000000.0, jpeg `ffd8ffd9` | `01012a0000000000d0cdb2a979420000ffd8ffd9` |
| Viewer frame: camera right (2), seq 7, capture 1000.25, server 1001.5, payload `JPEG` | `01010200070000000000000000428f4000000000004c8f404a504547` |

Notes added during implementation:

- `GET /api/health` also returns `"detector": "ready" | "loading" | "disabled" | "error" | "stalled"` and `"protocol": 1`. `stalled` = the inference loop has not run for 5 s.
- `GET /api/meta` and `GET /api/database` were removed on 2026-12-13 (no app used them).
- `GET /api/status` returns `{"cameras": {"front": {"status": "online", "in_fps": 29.7, "det_fps": 19.8, "latency_ms": 140, "infer_ms": 11.2, "source": "phone" | "file", "video_name": "..."}, ...}, "gpu": "cuda:0"}`. All four positions are always present.
- Settings has extra tuning fields (zones, real heights, smoother and approach values) so no threshold is hard-coded.
- `settings.zones["<camera>_<people|vehicles>"]` is `{x_min, x_max, y_min, y_max, polygon}`. When `polygon` (a list of `[x, y]` corners, normalised) is set, an object is in the zone when its bottom-centre point is inside the polygon. Front and back use a lane trapezoid (wide at the bottom of the frame, narrow at the horizon) so cars parked at the roadside do not warn. Left and right use the y band (lower 70%).
- `settings.ignore_regions` (added 2026-12-09, optional, protocol still v1): per camera `{"x1", "y1", "x2", "y2"}` (0..1, x1 < x2, y1 < y2) or `null`. A detection with at least `ignore_min_inside` (0.8) of its box inside is dropped before tracking, warnings and OCR (until 2026-12-09: its box centre inside), e.g. our own dashboard or bonnet at the bottom of the front camera. Default: `null` for every camera (nothing ignored). Set with `PATCH /api/settings` `{"ignore_regions": {"front": {"x1": 0, "y1": 0.85, "x2": 1, "y2": 1}}}`; `{"front": null}` clears it.
- **Our own car in the side cameras** (item 4, added 2026-12-09, optional, still v1): `settings.side_camera_facing` is `"rear"` (default: the side phones look back like mirrors) or `"forward"`. With `"rear"` our car's body is assumed at the left edge of the left camera (x 0 to `side_own_car_width` 0.35, y `side_own_car_top` 0.1 to 1) and the right edge of the right camera (x 0.65 to 1); `"forward"` swaps the sides. A box that lies at least `ignore_min_inside` (0.8) inside is dropped, so our own door is ignored but a car right next to us (only partly inside) is kept. A side camera with its own `ignore_regions` entry uses that instead; `side_own_car_width` 0 switches it off. **These are defaults, not measurements: once the phones are mounted, look at the side pictures and set the width / top (or an `ignore_regions` entry) to what our car really covers.**
- Left and right cameras warn only after an object has been in view for `side_min_track_s` (default 0.8 s). A parked car passes a side camera in well under a second while we drive; an overtaking car stays longer.
- **Per-camera frame rate and size** (2026-12-18, still v1): setting `camera_stream` `{"front": {"fps": 30, "width": 960, "height": 540}, "back": {"fps": 15, ...640x360}, "left": {"fps": 12, ...}, "right": {"fps": 12, ...}}` (fps 5-30, width 320-1280, height 180-720; stored in the `cameras` table). The `config` message a camera gets after `ack` carries its own values and `"adaptive": {"on": true, "rtt_ms": 400}`; it is sent again when these settings change (PATCH /api/settings). Backup videos use the same values. The old `stream_fps` / `stream_width` / `stream_height` stay for older apps. The front picture is bigger so far sign boards can be read; the side and back cameras send fewer frames to save Wi-Fi (the boxes are still moved at 30 fps by the smoother).
- **Adaptive sending** (phone page): when frames wait to be sent, frames are skipped, or the round trip is slower than `adaptive_rtt_ms`, the phone lowers its frame rate and JPEG quality in steps (down to 40%), and goes back up after 6 s of good Wi-Fi. Its `stats` message also has `"level"` (0.4..1) and `"quality"`. Setting `adaptive_stream`.
- **Phone camera** (2026-12-18): `/camera/live.html` can send the phone's own back camera (`getUserMedia`, HTTPS only: `run_server.bat https`) or a video from the phone. `hello.video_name` is `"phone camera"` for the camera.
- **Lane check without road filtering** (2026-12-18): the road model now runs on the front camera when `lane_check` is on, even with `road_auto` off (before, the lane check never ran with the default settings). The road area is still used for boxes only with `road_auto`.
- **Distance calibration** (2026-12-18): `POST /api/calibrate/distance {"camera": "front", "real_distance_m": 10, "track_id": 7 (optional), "apply": true}`. Put a car or a person at a measured distance; the server takes that track (else the biggest vehicle or person seen in the last second) and works out the view angle that makes it read that distance: `hfov = 2 x atan(long_side / 2 / (distance x box_height_px / real_height))`. Answer: `{"camera", "track_id", "cls", "box_height_px", "frame": [w, h], "distance_before_m", "real_distance_m", "hfov_before_deg", "hfov_deg", "ok", "applied", "message"?}`; `ok` is false (and nothing is applied) outside 40-120 degrees. 409 `NOTHING_TO_MEASURE` when nothing is in view.
- **Video and sensors agree on a hard jolt** (2026-12-18): while the front phone sends `motion` (within `sensors_max_age_s`), a jolt seen in the picture is saved only if the phone felt an up/down jerk of `incident_agree_g` (0.5 g) within `incident_agree_s` (1 s), and a jolt the phone felt (`jolt_g`) only if the picture jumped `incident_agree_shift` (0.02 of its height) in that time. A knock on the phone holder or a shaky picture alone is dropped. A crash (`jolt_crash_shift` picture jump, or `crash_g` on the phone) is saved at once. Without sensors the video alone decides, as before. `peak.source` is `"video+sensors"` for an agreed jolt. Setting `incident_need_both` turns the rule off.
- **Backup mode = live mode with a video instead of a phone** (2026-12-18, this backend-only repo): a video file plays as a camera in its own thread at `stream_fps`, fitted into the stream size and JPEG-encoded like a phone does, and enters the same live path (`Runtime.ingest`): one picture at a time, the newest picture of each camera is checked, boxes go to the apps as JSON. Nothing is processed ahead of time. With `backup_on_start` (default true) the server starts `videos/backup/<camera>.mp4` on every camera that has no phone once the detector is ready. A phone that connects on a position replaces its video. Routes: section 2. Whole-video processing (the old section 9: video jobs, playlist, processed MP4 files, `/api/playlist`, `/api/processed/*`, `/api/videos/jobs*`, the `playlist` field and message) was removed; `welcome` no longer has `playlist`.
- `GET /` redirects to `/app/` (the built React dashboard, served by the server when `clients/react-web/dist` exists), otherwise to `/docs`.
- Voice settings for viewers: `voice_gap_s` (min seconds between two sentences, default 4) and `voice_repeat_s` (the same warning code is not spoken again within this time, default 15). Viewers never cut a sentence off; a warning that arrives while speaking is skipped, not queued.
- In `overlay`, `distance_m` may be `null` when the box is too small to estimate.
- **Near-only boxes** (2026-12-13, optional field, still v1): objects get `"near": true | false | null`. A thing is near within the alert distance set for its row in Detection and alerts (`alerts.vehicles.alert_at_m` for cars, buses, trucks, motorcycles and bicycles; `alerts.people`; `alerts.potholes`; `alerts.speed_breakers`); a box too small to measure counts as far. Far objects are **not sent** unless `show_far` is on; `null` = not by distance (traffic lights, signs, boards). Apps draw near boxes red (`NEAR_COLOR` `#ef4444` in `clients/shared`, `kNear` in Flutter); traffic lights keep their lit colour and signs stay blue. Advanced group "Boxes".
- **Distance on portrait videos** (2026-12-13): `hfov_deg` is the camera's view across the LONG side of the picture (`focal_px` uses the long side). Before, portrait videos (e.g. 478 x 850) read about 1.8x too close. Default 67 (estimate for the Samsung Galaxy A16 main camera, about 26 mm; not measured).
- Lane change check (added 2026-12-10, still v1: two new warning codes, old apps just show the text). The road model's lane lines in the front picture (`server/app/core/lanes.py`) tell when the car moves into the left or right lane: it drifts from its usual place in the lane (`lane_drift` of the lane width for `lane_drift_s`) or a line passes under the car's middle. That side's camera (a car or person within `lane_side_m`) and the back camera (a car within `lane_back_m` in that lane; `back_picture_mirrored`) are then checked, and the **front** camera's warning gets `LANE_LEFT` / `LANE_RIGHT`: orange `"Car on left, stay in lane"` (or `"Person on left, ..."`, `"Car behind on left, ..."`) when the side is not clear, blue (`info`) `"Moving into left lane, left is clear"` when it is (setting `lane_say_clear`). A lane warning is put first among warnings of the same level. Apps show it as a red/blue banner in the middle of the front view (`laneBanner`) and say the blue one once too. Where the road has no painted lines nothing is said. Tested on one dashcam video (no false alarms after the width and crossing checks) and drawn lane changes; the warning comes about when the car's middle reaches the line in a quick (3 s) change, earlier in a slow one. Must be checked on Pakistani roads. All numbers are in the Advanced group "Lane change".
- `power` (added 2026-12-10, optional, still v1) in `/api/health` and every `stats`: `{"on_battery": true, "battery_percent": 86}` (`null`s when the laptop has no battery information). On battery the GPU is held to its power limit and detection is 3-5x slower (measured: 2-4 checks/s per camera instead of 8-15). The server logs a warning when the charger is pulled; the system check and System status screens show "Laptop on battery ... Plug in the charger." (`powerWarning` in `clients/shared`).
- Server speed settings (2026-12-10, no message change): `cv_threads` (1) and `torch_threads` (2) limit the CPU threads of OpenCV and torch, set once when the server starts. With 4 backup videos and the dashboard open the default (one thread per CPU) gave the front camera 12-15 checks/s, these give 15-17.
- `stats.latency_ms` is measured on the server only: frame received → detection result ready. Phone and laptop clocks are not synced, so `capture_ts_ms` is not used for latency.
- Camera nodes may send `{"type": "ping", "t": <number>}`; the server answers `{"type": "pong", "t": <same>, "server_time_ms": ...}` so the phone can show round-trip time.
- `warning_state` text examples: front `"Person ahead, 5 m"`, side `"Car on left"`, back `"Car behind"`. Narrow side slots may show only the object name.
- `stats` also has `"detector"` (same values as in `/api/health`) and `"errors"` (inference steps that failed and were skipped; detection keeps running), and every camera entry has `status`, `source` and `video_name`.

## 1. Message formats (WebSocket protocol v1)

All JSON messages have a `type` field. All box coordinates are normalised to 0..1 relative to the frame width and height, so any client size works. Camera positions are the strings `front`, `left`, `right`, `back`; in binary headers they use index 0, 1, 2, 3 in that order. Integers are little-endian.

**Camera node to server** (`ws://<laptop-ip>:8000/ws/camera/{position}`)

First message, text:

```json
{"type": "hello", "position": "front", "client": "camera-web/1.0", "width": 640, "height": 360, "fps": 30, "video_name": "road_front.mp4"}
```

Then one binary message per frame:

| Bytes | Field | Type | Notes |
| --- | --- | --- | --- |
| 0 | version | uint8 | 1 |
| 1 | msg\_type | uint8 | 1 = frame |
| 2-5 | seq | uint32 | Starts at 0, +1 per frame |
| 6-13 | capture\_ts\_ms | float64 | `performance.timeOrigin + performance.now()` on the phone |
| 14-15 | reserved | uint16 | 0 |
| 16-end | jpeg | bytes | The JPEG file |

Optional text message every 2 s: `{"type": "stats", "sent_fps": 29.8, "dropped": 3}`.

Optional text message `motion` (phase B, added 2026-12-09, still v1; only the front camera's is used): the phone's motion sensors and GPS speed, sent every 0.5 s while the page is on HTTPS and the phone allows it:

```json
{"type": "motion", "samples": [[1763540001100.5, 0.12, -0.40, 0.95, 9.70, -0.30, 1.10]], "speed_mps": 12.4, "speed_t": 1763540000900}
```

Each sample is `[t_ms, ax, ay, az, gx, gy, gz]`: `t_ms` on the same clock as `capture_ts_ms`, `a*` = `devicemotion.acceleration` (m/s², gravity removed), `g*` = `accelerationIncludingGravity` (may be left out: 4 numbers). At most 200 samples per message. `speed_mps` / `speed_t` (GPS speed and its time) are optional. Broken samples or values are dropped quietly and the camera stays connected; old servers ignore the message. `/api/status` and `stats` say `"sensors": true` for a camera that sent a usable `motion` within `sensors_max_age_s`.

**Server to camera node**

```json
{"type": "ack", "position": "front", "session_id": "c1f3", "server_time_ms": 1763540000000}
{"type": "config", "fps": 30, "jpeg_quality": 0.7, "width": 640, "height": 360}
{"type": "replaced", "reason": "another node took this position"}
{"type": "error", "code": "BAD_POSITION", "message": "position must be front, left, right or back"}
```

**Viewer to server** (`ws://<laptop-ip>:8000/ws/viewer`)

```json
{"type": "subscribe", "video": "auto"}
```

`video` is `auto` (default: front always, other cameras only while they have a warning), `all` (debug: every camera always) or `none` (data only).

**Server to viewer, binary frame**

| Bytes | Field | Type | Notes |
| --- | --- | --- | --- |
| 0 | version | uint8 | 1 |
| 1 | msg\_type | uint8 | 1 = frame |
| 2 | camera | uint8 | 0 front, 1 left, 2 right, 3 back |
| 3 | reserved | uint8 | 0 |
| 4-7 | seq | uint32 | Same seq as the phone sent |
| 8-15 | capture\_ts\_ms | float64 | From the phone |
| 16-23 | server\_ts\_ms | float64 | When the server received it |
| 24-end | jpeg | bytes | Forwarded unchanged |

**Server to viewer, text messages**

`welcome`, sent once on connect:

```json
{"type": "welcome", "protocol": 1, "server_version": "0.1.0",
 "cameras": [{"position": "front", "status": "online"}, {"position": "left", "status": "offline"}],
 "settings": {"...": "same object as GET /api/settings"}}
```

`overlay`, sent right after each forwarded frame, with the same `camera` and `seq`:

```json
{"type": "overlay", "camera": "front", "seq": 1234, "det_seq": 1230,
 "objects": [
   {"track_id": 7, "cls": "person", "conf": 0.82, "box": [0.41, 0.38, 0.49, 0.80], "predicted": true, "zone": "center", "distance_m": 5.4, "level": "danger"},
   {"track_id": 3, "cls": "car", "conf": 0.91, "box": [0.10, 0.45, 0.30, 0.70], "predicted": false, "zone": "left", "distance_m": 31.0, "level": "none"}
 ],
 "warning": {"level": "danger", "codes": ["PERSON_AHEAD"], "text": "Person ahead"}}
```

`box` is `[x1, y1, x2, y2]`. `predicted` is true when the box was extrapolated by the smoother rather than detected on this frame. `det_seq` is the frame the last real detection used.

`warning_state`, sent whenever any camera's level or codes change:

```json
{"type": "warning_state", "ts": 1763540001234,
 "cameras": {
   "front": {"level": "danger", "codes": ["PERSON_AHEAD"], "text": "Person ahead", "since": 1763540001100},
   "left":  {"level": "none", "codes": [], "text": "", "since": 1763539990000},
   "right": {"level": "caution", "codes": ["VEHICLE_RIGHT"], "text": "Car on right", "since": 1763540000800},
   "back":  {"level": "none", "codes": [], "text": "", "since": 1763539990000}}}
```

`camera_status`, on connect or disconnect of a node:

```json
{"type": "camera_status", "position": "left", "status": "offline"}
```

`stats`, once per second:

```json
{"type": "stats", "cameras": {"front": {"in_fps": 29.7, "det_fps": 19.8, "latency_ms": 140, "infer_ms": 11.2}}, "gpu": "cuda:0"}
```

`incident` (sent when an incident has been saved: by the driver, after a sudden brake or hard jolt the server saw in the front video,): `{"type": "incident", "id": 7, "cause": "sudden_brake", "camera": null, "codes": [], "ts": 1763540001100, "peak": {"decel_mps2": 5.6, "speed_before_kmh": 40}}`. `peak` (optional, added 2026-12-09, still v1) is what the server measured: `decel_mps2` and `speed_before_kmh` for `sudden_brake`, `shift` (jump of the picture, share of its height) and `usual_shift` for `hard_jolt`; absent for the driver's own saves. Apps may show it; old apps ignore it. From phone sensors (phase B) `peak` is `{"accel_g": 1.3, "source": "accelerometer"}` for a jolt, and `{"decel_mps2": 5.5, "source": "accelerometer"}` or `{"decel_mps2": 5.0, "speed_before_kmh": 54, "source": "gps"}` for a brake.

`incident_detected` (added 2026-12-09, optional, still v1; old apps ignore unknown types): sent at once when an incident is found or the driver presses Save, before the videos are written (writing takes about 3-4 minutes at low priority so detection keeps its speed): `{"type": "incident_detected", "cause": "hard_jolt", "status": "saving", "ts": 1763540001100, "peak": {...}}`. `status` is `"saving"` (writing now), `"queued"` (another incident is being written; this one waits, at most one waits) or `"dropped"` (one is being written and one already waits: this one is not saved). The usual `incident` message follows when its videos are written (not for `"dropped"`). The 90 s of pictures are copied at the moment of the incident, so nothing is lost while it waits.

## 2. REST API (JSON, base `http://<laptop-ip>:8000`)

| Method | Path | Phase | Purpose | Response |
| --- | --- | --- | --- | --- |
| GET | `/api/health` | 1 | Liveness and GPU check | `{"status":"ok","device":"cuda:0","model":"yolov8n.pt"}` |
| GET | `/api/status` | 1 | Per-camera online state, fps, latency | same shape as `stats` |
| GET | `/api/settings` | 1 | Current settings | `Settings` object |
| PATCH | `/api/settings` | 2 | Partial update, validated | updated `Settings` |
| GET | `/api/sources/videos` | 1 | Videos in `videos/` and each camera's backup video | `{"folder":"videos","videos":[{"path","name","size_mb"}],"backup":{"front":"videos/backup/front.mp4",...}}` |
| GET | `/api/sources/files` | 1 | Which video plays as which camera now | `{"running":{"front":"videos/backup/front.mp4"}}` |
| POST | `/api/sources/files` | 1 | Play videos as live cameras: `{"front":"videos/backup/front.mp4",...}`; `{}` = every backup video | `{"started":["front","left"]}` |
| DELETE | `/api/sources/files[?camera=front]` | 1 | Stop one camera's video, or all | `{"stopped":true,"positions":["front"]}` |
| GET | `/api/incidents?limit=100` | 2 | List incidents, newest first (section 3) | `{"count", "incidents": [Incident]}` |
| GET | `/api/incidents/{id}` | 2 | One incident | `Incident` |
| GET | `/api/incidents/{id}/picture` | 2 | Front picture (was planned as `snapshot.jpg`) | JPEG |
| GET | `/api/incidents/{id}/video/{camera}` | 2 | One camera's video (was planned as `clip.mp4`) | WebM (VP8) |
| DELETE | `/api/incidents/{id}` | 2 | Delete incident | `204` |
| POST | `/api/calibrate/distance` | 1 | Distance calibration from an object at a measured distance (section 1 notes) | `{"hfov_deg", "ok", "applied", ...}` |
| GET | `/camera` | 1 | Backup videos page: choose, start and stop the video of each camera | HTML |
| GET | `/camera/live.html` | 1 | Phone page: sends the phone's live camera (HTTPS) or a video from the phone | HTML |
| PUT | `/api/videos/upload?name=clip.mp4&camera=back` | 1 | Add a video to `videos/uploads/` (raw file as the body, at most 500 MB); then play it with `POST /api/sources/files` | `201 {"path","name","size_mb","camera"}` |

Errors use one shape: `{"error": {"code": "NOT_FOUND", "message": "incident inc_0099 not found"}}`. CORS allows all origins because everything runs on a private LAN.

## 3. Settings and incidents (Phase 2, database in `docs/database.md`)

Settings are stored in SQLite on the laptop. Every client sees the same values.

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | `/api/settings` | | `Settings` |
| PATCH | `/api/settings` | Part of `Settings`, nested, e.g. `{"volume": 0.6}` or `{"alerts": {"people": {"alert_at_m": 8}}}` | the full new `Settings` |
| POST | `/api/settings/alerts/reset` | | `Settings` after "Reset to recommended" (slide 35) |
| GET | `/api/settings/advanced` | `?all=true` (optional) | `[{"name", "group", "title", "value", "default", "min", "max", "step", "unit", "description"}]`: the few plain options of the Advanced screen (`SIMPLE_UI`, 2026-12-14); with `all=true` every fine-tuning number. PATCH refuses values outside min..max |
| GET | `/api/incidents?limit=100` | | `{"count": 3, "incidents": [Incident]}` newest first, `warnings` left empty |
| GET | `/api/incidents/{id}` | | `Incident` with `warnings` |
| DELETE | `/api/incidents/{id}` | | `204`, also deletes its videos folder |
| GET | `/api/incidents/{id}/video/{camera}` | | the camera's video file (WebM VP8, plays in browsers) |
| GET | `/api/incidents/{id}/picture` | | front picture (JPEG) for the incident list |
| POST | `/api/incidents` | `{"cause": "saved_by_driver"}` | `202 {"saving": true}`: saves the last `record_seconds` of every camera; an `incident` message follows when the videos are written. `409 NOT_SAVED` if nothing is recorded yet or one was saved within `incident_cooldown_s` |
| POST | `/api/settings/advanced/reset` | | `Settings` with every option and fine-tuning number back to its default |
| POST | `/api/incidents/sample` | `{"cause": "sudden_brake"}` | DEMO ONLY: saves a sample incident from `videos/test/*.webm` and sends the `incident` message |

PATCH errors (status 400): `UNKNOWN_SETTING`, `UNKNOWN_OBJECT`, `NOT_EDITABLE` (`model`, `device`), `INVALID_SETTING` (e.g. volume above 1, or an alert distance outside `min_m`..`max_m`).

After every successful change the server sends all viewers:

```json
{"type": "settings", "settings": {"...": "same object as GET /api/settings"}}
```

New `Settings` fields (slides 34 and 35):

| Field | Default | Meaning |
| --- | --- | --- |
| `volume` | 0.85 | Voice volume 0..1 (the database stores 0..100) |
| `speech_speed` | 1.0 | Speech rate, 0.5..2.0 |
| `beep` | true | Short beep before a spoken orange warning |
| `camera_on.{camera}` | true | false = no detection on that camera |
| `alerts.{object}.title` | "Vehicles" | Name shown on screen |
| `alerts.{object}.is_safety` | true for vehicles, people, traffic lights | "Safety" badge |
| `alerts.{object}.recommended_m` | | Value restored by "Reset to recommended" |
| `alerts.{object}.min_m`, `max_m` | | Limits for the minus and plus buttons |
| `alerts.{object}.phase` | 1 or 3 | 3 = not detected yet (signs, potholes...) |

`Incident`:

```json
{"id": 7, "cause": "sudden_brake", "happened_at": "2026-10-14T18:42:00", "length_s": 90,
 "front_picture": "7/front.jpg",
 "videos": {"front": "7/front.mp4", "left": "7/left.mp4", "right": "7/right.mp4", "back": "7/back.mp4"},
 "warnings": [{"camera": "front", "time_in_video_s": 85, "message": "Person crossing", "distance_m": 6, "colour": "orange", "was_spoken": true}]}
```

`cause` is `sudden_brake`, `hard_jolt` or `saved_by_driver` (slide 46). This replaces the earlier `manual` / `danger_warning` / `hard_brake` in DESIGN.md 3.8. Incidents are saved by the rolling 90 s recorder (section 6, built 2026-11-20): today only by the driver (`POST /api/incidents`, cause `saved_by_driver`). Videos are WebM (VP8) because browsers cannot play OpenCV's default MPEG-4 (`mp4v`).

New setting: `peripheral_side_factor` (1.5). With the vision type "peripheral vision" the left and right cameras warn this many times earlier, and the scheduler checks the side cameras first.

## 4. Transport notes

- Run the server with WebSocket compression off (`--ws-per-message-deflate false`, already in `run_server.bat`). JPEG frames do not get smaller, and compressing them for every viewer used a whole CPU core: viewers got about 17 fps instead of 30 with 4 cameras.
- Camera pages close their WebSocket when the phone screen turns off or the page is hidden, so viewers see the camera as offline instead of a frozen picture, and reconnect as soon as the page is visible again.

## 5. Warning rule details (changed after testing on a real dashcam video, 2026-11-20)

- Approach speed is the slope of a straight line fitted through the distances of the last `approach_window_s` (now 1.0 s, at least 4 points). Using only the first and last point turned box-size noise into fake "approaching fast" warnings.
- Once a warning code is orange it stays orange for `hold_seconds` after its last orange detection, so the colour does not flicker between orange and yellow.
- Lane zones (default lane per camera; the apps' Lane setup screen was removed on 2026-12-14 to keep the apps simple, change them with PATCH /api/settings if needed) are saved with `PATCH /api/settings` as `zones.<camera>_vehicles.polygon` and `zones.<camera>_people.polygon`. The default lane assumes the horizon at 45% of the picture height; a phone tilted down needs it lower.
- Backup mode fits frames into the stream size with black bars (never stretched) and keeps a small cached copy of HD videos in `server/data/video_cache/`.

### Closing-speed rule for vehicles ahead and behind (2026-11-20)

Front and back cameras, vehicles only (people still use distance alone). A car must cover at least `path_min_overlap` (0.3) of our path, the middle `path_width` (0.6) of the lane, measured against the narrower of the car and the path; beside our path it is at most yellow. In our path it is orange when:

- closer than `vehicle_close_m` (7 m), or
- within the object's alert distance (vehicles 20 m) and coming closer at `closing_speed_mps` (2 m/s) or faster, or
- it would reach us in under `ttc_danger_s` (3 s), within `approach_max_m` (20 m).

Otherwise yellow within `caution_factor` x alert distance (30 m). Only tracks seen in the current detection round can keep a warning alive. Measured on a 60 s city dashcam clip: orange went from 84% of the time to 38%, yellow from 9% to 46%.

## 6. Incident recorder (2026-11-20)

The server always keeps the last `record_seconds` (90) of every camera at `record_fps` (10), as references to the phones' JPEGs (about 60 MB for 4 cameras at 640 x 360, measured 2026-12-09). `POST /api/incidents` (the dashboard sends it on a 1-second long-press or the `S` key, cause `saved_by_driver`) snapshots that buffer and a background thread writes one WebM (VP8) per camera, the front picture (the phone's own JPEG) and the warnings that started in that time (`time_in_video_s`, message, distance, orange or yellow, orange counted as spoken). Since 2026-12-09 one writer thread at idle priority writes the cameras one after the other (4 at once took 4 CPU cores and the front camera fell from 19 to ~8 checks/s): a 90 s incident takes about 230 s, and the front camera loses about 1 check/s meanwhile. The snapshot (about 58 MB for 4 x 90 s) is taken at once, so a second incident can wait (at most one; a third is dropped, see `incident_detected`). This thread decodes the saved JPEGs to write video: the only JPEG decoding outside the inference thread, and only while an incident is being saved.

**Sudden brake and hard jolt (phase A, video only, 2026-12-09).** The phones send only video (no accelerometer, no GPS), so the server measures the car's own movement from the front picture (`server/app/core/incidents.py`). The inference thread only makes a 320 x 180 grey copy of the picture it already decoded (about 0.15 ms) and hands it to its own thread, `MotionWorker` (newest picture wins, never a queue), so detection rounds are not slowed. There the jolt is how far the whole picture jumps up or down between two pictures (`cv2.phaseCorrelate` on 160 x 90, every front picture), and the speed comes from road points moving down the picture (optical flow, every `motion_every_n`-th picture, default 2) with the flat-ground rule (`horizon_y.front`, `camera_height_m`), only while `brake_auto` is on. **Sudden brake is off (`brake_auto` = false) until phase B.** The speed read from the video jumps (a car passing close, sun glare, a hill): on 22 minutes of normal dashcam video the rules below gave about 22 false sudden brakes an hour, and no setting brought that under 1 an hour without missing most real brakes (2026-12-09). A phone's accelerometer measures braking directly, so sudden brake comes back with phase B. While it is off the optical flow is not run at all. `brake_auto` = true switches it on for tests (`eval_incidents.py` always measures it). **Sudden brake rules (when on):** speed readings from fewer than `motion_min_points` (25) road points are ignored, the speed is the median of the last 7 readings, and it must fall at `brake_decel_mps2` (4.0, about 0.4 g) or faster over `brake_window_s` (0.8 s) for `brake_min_s` (0.4 s), from at least `brake_min_speed_kmh` (15), by `brake_drop_ratio` (0.25), and stay down for `brake_confirm_s` (1 s; a misreading jumps back). Faster than `brake_max_decel_mps2` (12) is a measuring error. **Hard jolt:** a jump of `jolt_shift` (0.04 of the picture height) and `jolt_factor` (3) times the usual shaking of the last 2 s; within `jolt_pothole_window_s` (1.5 s) after a pothole or speed breaker came within `jolt_flat_near_m` (8 m) it is that pothole, unless it reaches `jolt_crash_shift` (0.15). A different scene (`motion_cut_response` 0.3: a looping video, a reconnect) or a gap resets it. The incident is saved `incident_after_s` (5 s) later with the same recorder, so the videos show what followed; the same cause is not saved again within `incident_cause_cooldown_s` (30 s); `incident_auto` switches both off. Today only **hard jolt** saves by itself (measured: 0 false jolts in 22 minutes, 30 of 30 made-up jolts found). All are Advanced settings, group "Incidents". The `incident` message gains an optional field `"peak"`, e.g. `{"decel_mps2": 5.6, "speed_before_kmh": 40}` or `{"shift": 0.07, "usual_shift": 0.002}`. Measure the rules on videos with `server/tools/eval_incidents.py`. **The speed is only right when `horizon_y.front` and `camera_height_m` are measured on the mounted camera.**

**Phase B: the front phone's own sensors (code and tests 2026-12-09; NOT yet tried on a real phone in a car).** When the front camera page runs on HTTPS (`run_server.bat https`, port 8443, self-signed certificate from `server/tools/make_cert.py`; plain http on 8000 stays the default) and the phone allows it, the page sends `motion` messages (section 1). `MotionWorker` handles them in its own thread (`IncidentDetector.update_sensors`):
- **Hard jolt:** the jerk along gravity (up/down, found from `accelerationIncludingGravity`) reaches `jolt_g` (1.0 g); within `jolt_pothole_window_s` after a pothole or speed breaker it is that pothole, unless any jerk reaches `crash_g` (2.5 g).
- **Sudden brake** (`sensor_brake`, default on; `brake_auto` for the video stays off): the acceleration along the car (the phone's screen axis made level; braking pushes towards the screen) stays at `brake_decel_mps2` (4.0) or more for `brake_min_s` (0.4 s) and no sample is below half of it; or the GPS speed falls at `brake_decel_mps2`..`brake_max_decel_mps2` (the steepest fall from a speed 1 s to `gps_brake_window_s` (3 s) earlier; GPS gives about 1 speed a second), from at least `brake_min_speed_kmh`, by `brake_drop_ratio`. `sensor_axis_sign` (+1/-1) flips the direction for a phone that reports it the other way.
- Same `incident_after_s`, cooldowns and `incident_auto` as phase A. Without `motion` messages nothing changes.

**What could not be tested here (needs a real phone in a car):** whether the phone's browser really gives devicemotion and GPS speed on our self-signed HTTPS page (Android Chrome must accept the certificate warning; an iPhone may need the certificate installed and trusted, and asks for motion permission on the Play tap); the axis direction (`sensor_axis_sign`) on a mounted phone; how much a phone in a holder shakes on Pakistani roads (so `jolt_g` / `crash_g` may need to change); and how often GPS speed comes. The tests (`server/tests/test_sensors.py`) use made-up samples.

## 7. Road area, traffic lights and stop signs (phase 3, part 1, 2026-11-27)

Still protocol v1: only new optional fields and values, old clients keep working.

- **Road model.** (Since 2026-12-14 `road_auto` and `road_filter` are off by default, so no objects are hidden by the road check; the model still finds the lane lines for the lane change check.) The server runs TwinLiteNet (`server/app/core/road.py`, weights `server/weights/twinlitenet.pth`, MIT) on the front and back cameras `road_fps` times per second. It marks the drivable road. Vehicles on those cameras get boxes and warnings only when there is road just around and under their bottom-centre (`road_check_side`, `road_check_below`). Without a fresh road result (`road_max_age_s`), or with `road_auto` off, the Lane setup area is used as before. People keep their own zones. With `road_filter` off (2026-12-13) there is no road check at all: every detected object gets a box and can warn.
- **`overlay.road`** (removed 2026-12-14): the server no longer sends the road area and the apps draw no green road shape (the team did not want it). Overlays have no `road` field.
- **New classes** (COCO, already in YOLOv8n): `"traffic light"` (group `traffic_lights`) and `"stop sign"` (group `traffic_signs`). They are detected while their row in Detection & alerts has `detect` on. They are not filtered by the road area.
- **`overlay.objects[].state`**: for a traffic light, the lit colour `"red"`, `"yellow"` or `"green"` (found from the box's pixels, `server/app/core/lights.py`); `null` when unknown and for all other classes. Apps draw a traffic light's box in that colour.
- **New warning codes** (front camera only): `RED_LIGHT` (text "Red light, stop"; orange within the traffic-light alert distance, yellow up to `caution_factor` times it), `YELLOW_LIGHT` (yellow), `STOP_SIGN` (yellow within the traffic-sign alert distance, text "Stop sign, 12 m"). Green lights give no warning. Apps show a red banner for RED_LIGHT / YELLOW_LIGHT and a blue banner for STOP_SIGN (slides 26-28).
- **New settings** (Advanced, group "Road area"): `road_auto`, `road_fps`, `road_max_age_s`, `road_check_side`, `road_check_below`, `road_min_area`, `road_min_found` (if the model finds less road than this share of the picture, e.g. sun glare, the Lane setup area is used). Group "Detection": `road_info_min_conf` (traffic lights and stop signs need at least this confidence to be shown or warn; round "P" signs were taken for stop signs). `real_heights_m` gains `"traffic light": 0.9` and `"stop sign": 0.75`.

## 8. Night vision, sign boards and our own model (phase 3, parts 2-4, 2026-11-28)

Still protocol v1 (new optional fields, values and one new message).

- **Night vision for detection** (`server/app/core/night.py`): when a picture's average brightness is below `night_dark_level`, the AI gets a brightened copy (CLAHE on lightness + gamma, `night_clahe_clip`, `night_gamma`; switch: `night_enhance`). The video sent to apps is never changed. In night view the apps draw thick boxes with labels (slide 30).
- **Sign boards, English and Urdu** (`server/app/core/ocr.py`, EasyOCR `ur` + `en`, models in `server/weights/easyocr/`). It runs in its own worker thread on the newest front picture `ocr_fps` times per second (newest wins), so detection never waits for it; this thread is the one exception to "models run only in the inference thread". A board is reported after the same text is read twice in a row (`ocr_same_ratio`); text on vehicles (number plates), small text (`ocr_min_height`) and unsure lines (`ocr_min_conf`) are ignored. Switched by the `sign_boards` row's `detect`.
  - New message `board`, sent once per new board (not again within `board_repeat_s`): `{"type": "board", "camera": "front", "text": "Model Town · Lahore 12 km", "lang": "en" | "ur", "box": [x1, y1, x2, y2], "conf": 0.8, "ts": 1763540001100}`. Lines are joined top to bottom with " · ". Apps show a blue banner for `board_show_s` and read it aloud when the `sign_boards` row has `announce` on.
  - 2026-12-13: `ocr_top` default 0.9 (was 0.7: the lower lines of tall boards were cut off; old databases are moved), up to 6 lines per board (was 3), an "I" read as `|`, `/`, `l`, `!` before a sector number is fixed (`|-10,/-11` -> `I-10, I-11`), and an Urdu board with English lines says those lines ("9th Avenue, Zero Point, Sectors, I-10, I-11") instead of "Urdu sign board".
  - Added 2026-12-09 (still protocol v1, optional field): `"say": "No entry"`, the board as a short English phrase to speak, from the table in `server/app/core/board_phrases.py` (English and Urdu boards, e.g. "SCHOOL ZONE" -> "School zone ahead, drive slow", "حد رفتار 40" -> "Speed limit 40"; unknown Urdu text -> "Urdu sign board"). Apps speak `say` when present, else `text`. The same board, or another reading with the same phrase, is not sent again within `board_repeat_s` (default 25 s).
  - Added 2026-12-09 (still v1): OCR noise is cleaned before the table is used: digits inside letter words become letters ("ST0P" -> "STOP", "|" -> "I"), and words one or two look-alike letters from a sign word are corrected ("MEN AT WDRK" -> "Road work ahead", "NO ENTR" -> "No entry"). New Advanced setting `ocr_fuzzy_max` (group "Sign boards (reading)", 0 to 2, default 2; 0 = exact words only). `text` is still sent as read.
  - Added 2026-12-09 (still v1): road sign names. A `road sign` object next to a board read within `board_sign_max_age_s` (default 3 s) whose text matches the phrase table gets that phrase as its `label` ("NO ENTRY" board -> "No entry", even if our sign model said "No left turn"). Without such a board the model's name is used only from `sign_model_min_conf` (default 0.9); weaker road signs are not sent. New Advanced settings: `sign_model_min_conf` (group "Road objects model") and `board_sign_max_age_s` (group "Sign boards (reading)").
  - Added 2026-12-09 (still v1): the same object found by both models (COCO and our own, e.g. a stop sign) is sent once: boxes of the same `cls` overlapping by `merge_iou` or more (default 0.5, Advanced group "Road objects model") are merged, the surer one is kept.
  - While a board is fresh, front overlays also carry it as an object: `{"track_id": -1, "cls": "sign board", "level": "info", "text": "...", ...}` (apps draw a blue box labelled with the text).
- **Our own model** (`server/weights/road_objects.pt`, trained by `server/tools/train_road_objects.py` on free CC BY 4.0 datasets): front camera, `road_objects_fps` times per second (its last result is reused between runs). New classes: `"pothole"` (group `potholes`), `"speed breaker"` (group `speed_breakers`), `"road sign"` (group `traffic_signs`, with `objects[].label`, e.g. "Speed limit 40", "No entry", "Children crossing"). Its stop sign is reported as `"stop sign"`.
  - Potholes and speed breakers lie flat, so their distance is measured from the ground: camera height (`camera_height_m`) x focal length / pixels between the box bottom and the horizon. They count only when on the road.
  - Changed 2026-12-09 (still v1): the horizon is the camera's own setting `horizon_y` (`{"front": 0.45, "left": 0.45, "right": 0.45, "back": 0.45}`, 0.05 to 0.95, from the top of the picture), not the top of the Lane setup trapezoid any more (that is where the lane drawing ends: 0.725 made a pothole 5 m away read 46 m). The Advanced setting `flat_horizon` is removed. **On the real mounted camera `horizon_y` must be measured:** take a picture on a flat straight road and set the height (0..1) where the road edges would meet far away. Change it with `PATCH /api/settings {"horizon_y": {"front": 0.43}}`; Lane setup does not show it yet.
  - Changed 2026-12-09 (still v1): people on the front and back cameras are now checked against the road model's road too (before, only vehicles were; people used only the Lane setup area, so a person crossing 6 m ahead with feet just above that area stayed "none" and was not even drawn). People get a smaller window around their feet, so someone on the footpath beside the road does not count: new Advanced settings `people_road_side` (default 0.01) and `people_road_below` (default 0.02), group "Road area". Without a fresh road result the Lane setup area decides, as before.
  - New warning codes (front camera): `POTHOLE` (orange within the potholes alert distance, yellow farther), `SPEED_BREAKER` (yellow), `ROAD_SIGN` (new level use: `"info"`, blue, text = the sign's label). Camera warning `level` can now be `"info"` when only a road sign is active.
  - Apps: blue banner for road signs and speed breakers (both together like slide 28), warning pill for potholes; road information (STOP_SIGN, ROAD_SIGN, SPEED_BREAKER, POTHOLE, YELLOW_LIGHT) is spoken once when it appears even when not orange.

## 9. Screen and sound notes for the apps

- **Every camera always shows** (2026-12-13, setting `show_all_cameras`, default true, asked by the team; changes the slides' rule): viewers in `auto` mode get every camera's video, and the apps show every slot's picture all the time (`slotShowsVideo(position, warning, allCameras)`). Off: side and back slots are black unless they warn (the slides).
- **Beep on the phone apps** (2026-12-13): React Native had no beep and Flutter's `SystemSound.alert` is silent on Android. Both now use Android's `ToneGenerator` (`BeepModule.kt` / `NativeModules.DABeep`, and the `da/beep` channel in Flutter's `MainActivity.kt`) before a spoken warning when `beep` is on.
