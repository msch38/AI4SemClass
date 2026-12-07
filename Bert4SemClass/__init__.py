import os
from datetime import datetime


def raafzeit(format: str = "%Y%m%d%H%M%S") -> str:
    return datetime.now().strftime(format)


cwd = os.path.dirname(os.path.realpath(__file__))
