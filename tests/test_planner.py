"""The 3D planner page repeats some sums of overcam/ in JavaScript. Both must agree, and its file must load."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from overcam.camera import OverheadCamera
from overcam.config import Config, load_config
from overcam.rig import Glide, Rig
from overcam.stations import stations
from overcam.view import View, direction

PAGE = Path(__file__).parent.parent / "tools" / "overhead_planner.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def page(code: str):
    """Runs the page's sums, without its panel and 3D view, and then `code`, which returns something."""
    sums = re.search(r"(const \$ = .*?)// -- state", PAGE.read_text(encoding="utf-8"), re.S).group(1)
    script = f"const window = {{}}; {sums}\nconsole.log(JSON.stringify((() => {{ const s = fresh(); {code} }})()))"
    out = subprocess.run(["node", "-"], input=script, capture_output=True, check=True, encoding="utf-8").stdout
    return json.loads(out)


def test_starts_with_the_controllers_own_stations(tmp_path):
    f = tmp_path / "overhead.yaml"
    f.write_text(page("return toYaml(s)"), encoding="utf-8")
    assert load_config(str(f)) == Config()


def test_same_pan_tilt_coverage_and_pull():
    cfg = Config()
    rig, v = Rig(cfg.rig), View(cfg.view)
    got = page("""return [1, -1, 0].flatMap(h => placesOf(s, h).map(p =>
                  [look(p), cover(p, h, 84).share, tensions(s, p, [1, -.5, .3])]))""")
    for ((half, _), q), (look, share, pull) in zip(stations(cfg, rig).items(), got, strict=True):
        assert look == pytest.approx(q.look)
        assert pull == pytest.approx(rig.tensions(q.eye, (1, -0.5, 0.3)))
        xs = {1: np.arange(14.5, 28, 0.5), -1: np.arange(0.5, 14, 0.5), 0: np.arange(0.5, 28, 0.5)}[half]
        seen = [v.inside(*v.pixel(*direction(q.eye, (x, y, 1.0))[:2], *q.look))
                for x in xs for y in np.arange(0.25, 15, 0.5)]
        assert share == pytest.approx(np.mean(seen))


@pytest.mark.parametrize("pulley, high, mass", [
    (8.5, 7.2, 5), (8.5, 8.0, 5), (9.5, 7.2, 5), (8.5, 7.2, 28), (7.0, 7.2, 5)])
def test_both_refuse_the_same_rigs(pulley, high, mass):
    c = Config().rig
    c.anchors, c.high, c.mass_kg = tuple((x, y, pulley) for x, y, _ in c.anchors), (23.0, 13.0, high), mass
    try:
        Rig(c).check()
        fine = True
    except ValueError:
        fine = False
    fault = page(f"Object.assign(s.setup, {{pulley: {pulley}, high: {high}, mass: {mass}}}); return rigFault(s)")
    assert (fault == "") == fine


def test_flights_take_as_long_as_the_controllers():
    cam = OverheadCamera(Config(), detect=False)
    c, r = cam.cfg.director, cam.cfg.rig
    a, b = cam.stations[1, 0], cam.stations[-1, 1]
    cam.path = Glide(a.eye, r.max_speed, r.max_accel, c.gain, r.ease_s, (cam.rig.low, cam.rig.high))
    cam.angles = Glide((*a.look, 0.0), c.turn_speed, c.turn_accel, c.gain, c.ease_s)
    t = 0.0
    while cam._at() != (-1, 1):
        cam.path.step(b.eye, 0.02)
        cam.angles.step((*b.look, 0.0), 0.02)
        t += 0.02
    assert page("return flightTime(s, s.right[0], placesOf(s, -1)[1])") == pytest.approx(t, abs=0.03)


def test_a_changed_file_goes_there_and_back(tmp_path):
    text = page("""s.left = [[18, 3, 6, 8, 7, 1]]; s.right.pop(); s.rotate = 0;
                   Object.assign(s.setup, {hfov: 75, pulley: 9.5, low: 6.5, high: 8.2, mass: 6, near: 5, speed: 3});
                   return toYaml(s)""")
    f = tmp_path / "overhead.yaml"
    f.write_text(text, encoding="utf-8")
    c = load_config(str(f))
    assert (c.view.hfov_deg, c.rig.mass_kg, c.rig.max_speed, c.director.rotate_s) == (75, 6, 3, 0)
    assert c.rig.anchors[0] == (-2.5, -5, 9.5) and c.rig.low == (5, -2.1, 6.5)
    assert len(c.director.right) == 2 and c.director.left == [[18, 3, 6, 8, 7, 1]]
    assert page(f"return toYaml(fromYaml({json.dumps(text)}))") == text
