"""RoboCare VLA: autonomous hospital humanoid (Unitree G1) in MuJoCo, Apple Silicon only."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
G1_SCENE = ROOT / "third_party" / "menagerie" / "unitree_g1" / "scene_with_hands.xml"
