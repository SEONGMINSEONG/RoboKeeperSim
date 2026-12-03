"""All sensing checks run offline; no hardware or ROS nodes are started."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
