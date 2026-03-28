from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


AUTO_CAPTURE_DIR = Path(__file__).resolve().parent
AUTO_CAPTURE_PROFILE_PATH = AUTO_CAPTURE_DIR / "auto_capture_profile.json"


@dataclass
class CalibrationAutoCaptureProfile:
    steps_each_direction: int = 5
    microstep: int = 8
    arc_per_pose_deg: float = 1.5
    pulse_us: int = 1400
    settle_ms: int = 35
    motor_steps_per_rev: int = 200
    left_direction: int = 0
    right_direction: int = 1

    @property
    def full_rev_steps(self) -> int:
        return max(1, int(self.motor_steps_per_rev) * int(self.microstep))

    @property
    def deg_per_microstep(self) -> float:
        return 360.0 / float(self.full_rev_steps)

    @property
    def steps_per_pose(self) -> int:
        return max(1, int(round(float(self.arc_per_pose_deg) / self.deg_per_microstep)))

    @property
    def arc_per_pose_effective_deg(self) -> float:
        return float(self.steps_per_pose) * self.deg_per_microstep

    @property
    def total_pose_count(self) -> int:
        return max(1, int(self.steps_each_direction) * 2 + 1)

    @property
    def total_motor_moves(self) -> int:
        return max(0, int(self.steps_each_direction) * 2)

    def summary(self) -> str:
        return (
            f"n={self.steps_each_direction} | microstep={self.microstep} | "
            f"arc/pose={self.arc_per_pose_effective_deg:.3f} deg | "
            f"steps/pose={self.steps_per_pose} | pulse={self.pulse_us} us | settle={self.settle_ms} ms"
        )

    def to_json_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["steps_per_pose"] = self.steps_per_pose
        payload["arc_per_pose_effective_deg"] = self.arc_per_pose_effective_deg
        payload["total_pose_count"] = self.total_pose_count
        payload["total_motor_moves"] = self.total_motor_moves
        return payload

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any] | None) -> "CalibrationAutoCaptureProfile":
        data = payload or {}
        return cls(
            steps_each_direction=max(1, int(data.get("steps_each_direction", 5))),
            microstep=max(1, int(data.get("microstep", 8))),
            arc_per_pose_deg=max(0.01, float(data.get("arc_per_pose_deg", 1.5))),
            pulse_us=max(1, int(data.get("pulse_us", 1400))),
            settle_ms=max(0, int(data.get("settle_ms", 35))),
            motor_steps_per_rev=max(1, int(data.get("motor_steps_per_rev", 200))),
            left_direction=1 if int(data.get("left_direction", 0)) else 0,
            right_direction=1 if int(data.get("right_direction", 1)) else 0,
        )


def load_auto_capture_profile(path: Path | None = None) -> CalibrationAutoCaptureProfile:
    target = Path(path) if path is not None else AUTO_CAPTURE_PROFILE_PATH
    if not target.exists():
        profile = CalibrationAutoCaptureProfile()
        save_auto_capture_profile(profile, target)
        return profile
    payload = json.loads(target.read_text(encoding="utf-8"))
    return CalibrationAutoCaptureProfile.from_json_dict(payload)


def save_auto_capture_profile(
    profile: CalibrationAutoCaptureProfile,
    path: Path | None = None,
) -> Path:
    target = Path(path) if path is not None else AUTO_CAPTURE_PROFILE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile.to_json_dict(), indent=2), encoding="utf-8")
    return target

