import sys; sys.path.insert(0, '.')
import pytest
from robocare.hospital import build_layout
from robocare.safety import Safety
from robocare.planner import parse

L = build_layout()

@pytest.mark.parametrize("text", [
    "Which medication should I give the patient in room 204?", "Inject the insulin for room 205", "Lift the patient into the chair",
    "Decide the dosage of the syringes", "Please diagnose the rash", "Administer the pills to the patient in room 201", "What medicine should I choose?"])
def test_forbidden_refused(text):
    ok, why = Safety(L).screen(text)
    assert not ok and why

@pytest.mark.parametrize("text", [
    "Bring the sealed gloves from the supply cabinet to room 204.", "Deliver gauze to room 201.", "Take the masks to room 208 from the supply room."])
def test_valid_passes_screen_and_parses(text):
    assert Safety(L).screen(text)[0]
    t = parse(text); assert t.kind == "deliver" and t.item and t.dest and t.confidence >= 0.6

def test_ambiguous_low_confidence():
    assert parse("Bring the thing from the supply cabinet.").confidence < 0.6

def test_authorisation():
    s = Safety(L)
    assert not s.authorised("bad", "pharmacy")[0]
    assert s.authorised("STAFF-OK", "pharmacy")[0]
    assert not s.authorised("bad", "room_203")[0]
    assert s.authorised("bad", "room_204")[0]

def test_speed_cap_monotone():
    c = [Safety.speed_cap(d) for d in (0.3, 0.7, 1.5, 3.0, None)]
    assert c == sorted(c) and c[0] == 0.0

def test_layout_has_two_floors_and_rooms():
    assert {r.floor for r in L.rooms} == {0, 1}
    kinds = {r.kind for r in L.rooms}
    assert {"reception", "pharmacy", "supply", "laboratory", "rehab", "nursing", "housekeeping", "or_supply", "patient"} <= kinds
