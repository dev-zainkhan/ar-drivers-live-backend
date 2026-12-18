"""Video and sensors must agree on a hard jolt while the front phone sends its sensors (2026-12-18)."""
from app.core.incidents import G, IncidentDetector, Motion, SensorBatch, SensorSample
from app.models.schemas import Settings

UP = (0.0, G, 0.0)  # gravity along the phone's y axis (held upright)


def sample(t, up=0.0):
    """A sensor sample with this up/down jerk (m/s2)."""
    return SensorSample(t, (0.0, up, 0.0), UP)


def quiet_video(det, t0, t1, step=0.05, shake=0.002):
    """Normal driving pictures (small shaking) from t0 to t1; returns any incident."""
    out, t = None, t0
    while t < t1:
        out = out or det.update(Motion(t, shake, 0.9, None, False))
        t += step
    return out


def quiet_sensors(det, t0, t1, step=0.02):
    """Normal sensor samples from t0 to t1."""
    return det.update_sensors(SensorBatch([sample(t0 + i * step, 0.3) for i in range(int((t1 - t0) / step))]))


def test_video_jolt_alone_is_an_incident_without_sensors():
    det = IncidentDetector(Settings())
    quiet_video(det, 0, 2.5)
    assert det.update(Motion(2.5, 0.06, 0.9, None, False))[0] == "hard_jolt"


def test_video_jolt_needs_the_sensors_when_they_are_on():
    det = IncidentDetector(Settings())
    quiet_sensors(det, 0, 2.5)
    quiet_video(det, 0, 2.5)
    assert det.update(Motion(2.5, 0.06, 0.9, None, False)) is None  # waits for the sensors
    hit = det.update_sensors(SensorBatch([sample(2.55, 0.8 * G)]))  # the phone felt it too
    assert hit[0] == "hard_jolt" and hit[1]["source"] == "video+sensors"


def test_video_jolt_the_phone_did_not_feel_is_dropped():
    det = IncidentDetector(Settings())
    quiet_sensors(det, 0, 2.5)
    quiet_video(det, 0, 2.5)
    assert det.update(Motion(2.5, 0.06, 0.9, None, False)) is None
    assert quiet_sensors(det, 2.5, 4.0) is None
    assert quiet_video(det, 2.55, 5.0) is None
    assert det.unconfirmed == 1


def test_a_crash_sized_picture_jump_is_saved_at_once():
    det = IncidentDetector(Settings())
    quiet_sensors(det, 0, 2.5)
    quiet_video(det, 0, 2.5)
    assert det.update(Motion(2.5, 0.2, 0.9, None, False))[0] == "hard_jolt"


def test_a_knock_on_the_phone_holder_is_not_an_accident():
    det = IncidentDetector(Settings())
    quiet_video(det, 0, 2.5)
    quiet_sensors(det, 0, 2.5)
    assert det.update_sensors(SensorBatch([sample(2.5, 1.2 * G)])) is None  # waits for the picture
    assert quiet_video(det, 2.5, 4.0) is None  # the picture never jumped
    assert det.unconfirmed == 1


def test_sensor_jolt_confirmed_by_the_picture():
    det = IncidentDetector(Settings())
    quiet_video(det, 0, 2.5)
    quiet_sensors(det, 0, 2.5)
    assert det.update_sensors(SensorBatch([sample(2.5, 1.2 * G)])) is None
    hit = det.update(Motion(2.6, 0.03, 0.9, None, False))
    assert hit[0] == "hard_jolt" and hit[1]["source"] == "video+sensors"


def test_a_crash_felt_by_the_phone_is_saved_at_once_and_the_rule_can_be_turned_off():
    det = IncidentDetector(Settings())
    quiet_video(det, 0, 2.5)
    assert det.update_sensors(SensorBatch([sample(2.5, 3.0 * G)]))[0] == "hard_jolt"
    det = IncidentDetector(Settings(incident_need_both=False))
    quiet_video(det, 0, 2.5)
    assert det.update_sensors(SensorBatch([sample(2.5, 1.2 * G)]))[0] == "hard_jolt"
