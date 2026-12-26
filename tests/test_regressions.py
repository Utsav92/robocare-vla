import sys; sys.path.insert(0, '.')
import numpy as np, pytest
from robocare.sim import HospitalSim
from robocare.robot import RoboCareAgent


def test_carried_package_is_ahead_of_torso():
    s = HospitalSim(n_people=0); s.reset((-10, -3, 0.0))
    s.attach("pkg_gloves")
    for _ in range(100): s.step(0, 0, 0.02)
    t = s.d.body("torso_link"); rel = t.xmat.reshape(3, 3).T @ (s.d.body("pkg_gloves").xpos - t.xpos)
    assert rel[0] > 0.15, rel          # was behind the torso when the weld sign was wrong


def test_trolley_is_ahead_of_pelvis_when_pushed():
    s = HospitalSim(n_people=0); s.reset((-18.9, -0.9, 0.0)); s.push_attach("trolley_0")
    for _ in range(100): s.step(0, 0, 0.02)
    p = s.d.body("pelvis"); rel = p.xmat.reshape(3, 3).T @ (s.d.body("trolley_0").xpos - p.xpos)
    assert 0.6 < rel[0] < 1.2, rel


@pytest.fixture(scope="module")
def agent():
    a = RoboCareAgent(seed=33, n_people=0); a.survey(); return a


def test_drop_inside_elevator_recovers_and_delivers(agent):
    agent.reset_episode((-14, -2.8, 0.0), False)
    r = agent.run_instruction("Bring the sealed gloves to room 204.", drop_at=31.0)    # ~31 s after grasp = during the elevator ride
    assert r["status"] == "success" and r["recovered"] is True


def test_trolley_push_from_awkward_start_near_door_jamb(agent):
    agent.reset_episode((-16.4, -3.25, 2.26), False)
    r = agent.run_instruction("Push the supply trolley to the reception.")
    assert r["status"] == "success" and r["park_err_m"] < 0.35
