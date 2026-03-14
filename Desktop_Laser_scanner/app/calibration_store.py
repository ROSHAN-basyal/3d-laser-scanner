import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class BundleResult:
    success: bool
    message: str
    path: Optional[Path] = None
    payload: Optional[dict[str, Any]] = None


class CalibrationBundleStore:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.base_dir = self.project_root / "LaserScannerDatasets" / "_calibration_bundles"
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def set_project_root(self, project_root: Path) -> None:
        self.project_root = project_root
        self.base_dir = self.project_root / "LaserScannerDatasets" / "_calibration_bundles"
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def load(self, path: Path) -> BundleResult:
        if not path.exists():
            return BundleResult(False, "Bundle file not found.")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return BundleResult(False, f"Bundle parse failed: {exc}")
        if not isinstance(payload, dict):
            return BundleResult(False, "Invalid bundle payload.")
        return BundleResult(True, "Bundle loaded.", path=path, payload=payload)

    def save_bundle(
        self,
        name: str,
        camera_hash: str,
        camera_part: Optional[dict[str, Any]],
        laser_part: Optional[dict[str, Any]],
        note: str = "",
    ) -> BundleResult:
        bundle_type = self._resolve_type(camera_part, laser_part)
        if bundle_type == "invalid":
            return BundleResult(False, "Bundle must contain camera part, laser part, or both.")

        bundle_id = uuid.uuid4().hex[:12]
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        payload = {
            "bundle_id": bundle_id,
            "name": (name or f"calibration_{bundle_id}").strip(),
            "created_at": created_at,
            "camera_hash": camera_hash,
            "type": bundle_type,
            "camera_intrinsics": camera_part,
            "laser_plane": laser_part,
            "note": note,
            "schema_version": 1,
        }
        return self._write_payload(payload)

    def save_copy_from_payload(self, payload: dict[str, Any], name: str) -> BundleResult:
        cloned = json.loads(json.dumps(payload))
        cloned["bundle_id"] = uuid.uuid4().hex[:12]
        cloned["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        cloned["name"] = (name or f"{payload.get('name', 'calibration')}_copy").strip()
        cloned["type"] = self._resolve_type(cloned.get("camera_intrinsics"), cloned.get("laser_plane"))
        if cloned["type"] == "invalid":
            return BundleResult(False, "Edited payload no longer represents a valid calibration bundle.")
        return self._write_payload(cloned)

    def stitch(self, camera_bundle: dict[str, Any], laser_bundle: dict[str, Any], name: str) -> BundleResult:
        camera_part = camera_bundle.get("camera_intrinsics")
        laser_part = laser_bundle.get("laser_plane")
        if camera_part is None or laser_part is None:
            return BundleResult(False, "Stitch requires one bundle with camera data and one with laser data.")
        camera_hash = str(camera_bundle.get("camera_hash") or laser_bundle.get("camera_hash") or "")
        return self.save_bundle(name=name, camera_hash=camera_hash, camera_part=camera_part, laser_part=laser_part)

    def swap_camera(self, full_bundle: dict[str, Any], camera_bundle: dict[str, Any], name: str) -> BundleResult:
        laser_part = full_bundle.get("laser_plane")
        camera_part = camera_bundle.get("camera_intrinsics")
        if laser_part is None or camera_part is None:
            return BundleResult(False, "Swap camera requires full bundle + camera bundle.")
        camera_hash = str(camera_bundle.get("camera_hash") or full_bundle.get("camera_hash") or "")
        return self.save_bundle(name=name, camera_hash=camera_hash, camera_part=camera_part, laser_part=laser_part)

    def swap_laser(self, full_bundle: dict[str, Any], laser_bundle: dict[str, Any], name: str) -> BundleResult:
        camera_part = full_bundle.get("camera_intrinsics")
        laser_part = laser_bundle.get("laser_plane")
        if camera_part is None or laser_part is None:
            return BundleResult(False, "Swap laser requires full bundle + laser bundle.")
        camera_hash = str(full_bundle.get("camera_hash") or laser_bundle.get("camera_hash") or "")
        return self.save_bundle(name=name, camera_hash=camera_hash, camera_part=camera_part, laser_part=laser_part)

    @staticmethod
    def is_full_bundle(payload: dict[str, Any]) -> bool:
        return payload.get("camera_intrinsics") is not None and payload.get("laser_plane") is not None

    @staticmethod
    def _resolve_type(camera_part: Optional[dict[str, Any]], laser_part: Optional[dict[str, Any]]) -> str:
        has_camera = camera_part is not None
        has_laser = laser_part is not None
        if has_camera and has_laser:
            return "full"
        if has_camera:
            return "camera-only"
        if has_laser:
            return "laser-only"
        return "invalid"

    def _write_payload(self, payload: dict[str, Any]) -> BundleResult:
        bundle_id = str(payload.get("bundle_id") or uuid.uuid4().hex[:12])
        bundle_dir = self.base_dir / bundle_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        path = bundle_dir / "bundle.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return BundleResult(True, "Bundle saved.", path=path, payload=payload)
