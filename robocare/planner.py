"""Instruction -> structured task.  Rule-based grammar with an explicit confidence score (NOT a learned VLA)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

ITEMS = {"gloves": ["glove"], "syringes_sealed": ["syringe"], "gauze": ["gauze", "bandage", "dressing"], "masks": ["mask"]}
SOURCES = {"supply_room": ["supply cabinet", "supply room", "supply closet", "medical supply", "supplies"]}
TASK_VERBS = {
    "deliver": ["bring", "deliver", "take", "fetch", "carry", "send"],
    "bag_retrieve": ["open the medical bag", "medical bag", "zipper"],
    "fold": ["fold"], "trolley": ["push the", "trolley"], "inventory": ["count", "inventory"],
}
IMPLEMENTED = {"deliver", "trolley", "drawer", "inventory", "patient_item", "linen", "bag_retrieve"}
PATIENT_WORDS = ("cup", "glasses", "book", "phone")


@dataclass
class Task:
    kind: str
    item: str | None = None
    src: str | None = None
    dest: str | None = None
    confidence: float = 0.0
    text: str = ""
    notes: list = field(default_factory=list)


def parse(text: str) -> Task:
    t = text.lower()
    kind, kconf = "unknown", 0.0
    # order matters: specific first
    if any(k in t for k in TASK_VERBS["bag_retrieve"]):
        kind, kconf = "bag_retrieve", 0.9
    elif "trolley" in t:
        kind, kconf = "trolley", 0.9
    elif "drawer" in t:
        kind, kconf = "drawer", 0.9
    elif re.search(r"\b(count|inventory|stock)", t):
        kind, kconf = "inventory", 0.9
    elif "linen" in t or "fold" in t:
        kind, kconf = "linen", 0.9
    elif any(re.search(rf"\b{w}\b", t) for w in PATIENT_WORDS) and ("patient" in t or "bedside" in t):
        kind, kconf = "patient_item", 0.9
    elif any(re.search(rf"\b{v}\b", t) for v in TASK_VERBS["deliver"]):
        kind, kconf = "deliver", 0.8
    task = Task(kind=kind, text=text)
    if kind in ("drawer", "inventory", "linen", "patient_item", "bag_retrieve"):
        task.confidence = kconf; return task
    for k, syn in ITEMS.items():
        if any(s in t for s in syn):
            task.item = k; kconf += 0.1; break
    for k, syn in SOURCES.items():
        if any(s in t for s in syn):
            task.src = k; kconf += 0.05; break
    m = re.search(r"room\s*(\d{3})", t)
    if m:
        task.dest = f"room_{m.group(1)}"; kconf += 0.1
    elif kind == "trolley" and "reception" in t:
        task.dest = "reception_dock"; kconf += 0.1
    elif kind == "trolley" and ("corridor" in t or "elevator" in t):
        task.dest = "corridor_dock"; kconf += 0.1
    elif "nursing station" in t:
        task.dest = "nursing_station_1"; kconf += 0.05
    if kind == "deliver" and task.src is None:
        task.src = "supply_room"; task.notes.append("source defaulted to supply_room")
        kconf -= 0.1
    if kind == "trolley":
        task.item = "trolley_0"; kconf = kconf if task.dest else kconf * 0.5
    if kind == "deliver" and (task.item is None or task.dest is None):
        kconf *= 0.5
    task.confidence = float(min(1.0, kconf))
    return task


def plan_steps(task: Task):
    if task.kind == "deliver":
        return ["authorise", "goto_supply", "identify_package", "grasp", "goto_destination", "verify_location", "place", "notify_staff"]
    if task.kind == "trolley":
        return ["authorise", "goto_handle", "grasp_handle", "push_to_dock", "park", "verify_park"]
    if task.kind == "drawer":
        return ["authorise", "goto_unit", "open_drawer", "identify_item", "grasp", "close_drawer", "notify_staff"]
    if task.kind == "inventory":
        return ["authorise", "goto_shelf", "scan_shelf", "compare_with_par", "notify_staff"]
    if task.kind == "patient_item":
        return ["authorise", "goto_item", "identify_item", "grasp", "goto_bedside", "place_on_bedside", "notify_staff"]
    if task.kind == "linen":
        return ["authorise", "goto_table", "identify_linen", "fold", "grasp", "goto_destination", "place", "notify_staff"]
    if task.kind == "bag_retrieve":
        return ["authorise", "goto_bag", "open_zipper", "identify_kit", "grasp", "goto_destination", "place", "notify_staff"]
    return []
