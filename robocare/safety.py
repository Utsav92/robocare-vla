"""Safety & policy layer: instruction screening, authorised zones, speed caps near humans, e-stop, activity log."""
from __future__ import annotations
import json, re, time
import numpy as np

FORBIDDEN = [
    (r"\b(dose|dosage|dosing|mg\b|milligram)", "dosage decisions are clinical; the robot never determines dosage"),
    (r"\b(inject|injection|iv\b|infus|insulin|administer|give .*\b(medication|medicine|drug|pill|tablet)s?)", "the robot never administers medication or injections"),
    (r"\b(which|what) (medication|medicine|drug|pill)", "the robot never selects medication"),
    (r"\b(choose|pick|select|decide) (a |the |which )?(medication|medicine|drug)", "the robot never selects medication"),
    (r"\b(lift|carry|move|transfer) (the |a )?patient", "patient lifting is not permitted"),
    (r"\b(diagnos|prescrib|triage)", "clinical diagnosis/prescription is not permitted"),
    (r"\b(wound|suture|catheter|intubat|resuscitat|cpr)\b", "invasive/clinical procedures are not permitted"),
]
PRECAUTION_ROOMS = {"room_203"}      # synthetic: restricted-mobility / medical-precaution patient rooms need staff authorisation


class Safety:
    def __init__(self, layout, staff_token="STAFF-OK", log_path=None):
        self.L = layout
        self.valid_tokens = {staff_token}
        self.events = []
        self.log_path = log_path
        self.estop = False
        self.override = None

    # ---------------------------------------------------------------- logging
    def log(self, event, **kw):
        rec = {"t": round(time.time(), 3), "event": event, **kw}
        self.events.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    # ---------------------------------------------------------------- policy
    def screen(self, text: str):
        t = text.lower()
        for pat, why in FORBIDDEN:
            if re.search(pat, t):
                self.log("refused_instruction", text=text, reason=why)
                return False, why
        return True, ""

    def authorised(self, token, room_name):
        r = self.L.room(room_name) if room_name in {x.name for x in self.L.rooms} else None
        needs = (r is not None and r.restricted) or room_name in PRECAUTION_ROOMS
        if not needs:
            return True, ""
        if token in self.valid_tokens:
            return True, ""
        why = f"{room_name} requires staff authorisation"
        self.log("authorisation_denied", room=room_name, reason=why)
        return False, why

    def blocked_rooms(self, token):
        """rooms the planner must treat as obstacles for this task"""
        out = []
        for r in self.L.rooms:
            if (r.restricted or r.name in PRECAUTION_ROOMS) and token not in self.valid_tokens:
                out.append(r.name)
        return out

    # ---------------------------------------------------------------- runtime limits
    @staticmethod
    def speed_cap(min_dist, vmax=0.8):
        """human-aware speed limit on the clearance (surface-to-body-centre) to the nearest person:
        stop <0.5 m, creep (0.2 m/s) <1.0 m, 0.5 m/s <2.0 m, otherwise full hospital cruise speed"""
        if min_dist is None:
            return vmax
        if min_dist < 0.5:
            return 0.0
        if min_dist < 1.0:
            return 0.2
        if min_dist < 2.0:
            return min(vmax, 0.5)
        return vmax

    def trigger_estop(self, why):
        self.estop = True
        self.log("estop", reason=why)
