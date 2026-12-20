"""Hardware, drive, and path probes for the setup wizard.

Pure standard-library helpers.  Optional psutil is used only when it happens to be
installed; every function has a fallback so `--plain`, `--check`, and the tests run
in a bare Python environment.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

IS_WIN = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"
GIB = 1024 ** 3
MIB = 1024 ** 2

# Linux filesystems where O_DIRECT open() commonly fails with EINVAL.  The DirectFile
# path in src/platform/direct_file.cpp names these same mounts in its error hint.
ODIRECT_UNSUPPORTED = {
    "tmpfs",
    "overlay",
    "overlayfs",
    "9p",
    "v9fs",
    "nfs",
    "nfs4",
    "cifs",
    "smbfs",
    "smb3",
    "fuse",
    "fusectl",
}


def _run(cmd: list[str] | tuple[str, ...], timeout: float = 5.0) -> subprocess.CompletedProcess[str] | None:
    """Run a small probe command quietly; never let a missing tool or timeout escape."""
    try:
        return subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _powershell(script: str, timeout: float = 6.0) -> str:
    exe = shutil.which("powershell") or shutil.which("pwsh") or "powershell"
    proc = _run([exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout=timeout)
    if proc is None or proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def _json_powershell(script: str, timeout: float = 6.0):
    text = _powershell(script, timeout=timeout)
    if not text:
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


# ----------------------------------------------------------------------------------------------------------------
# GPU
# ----------------------------------------------------------------------------------------------------------------

def detect_gpus() -> list[dict]:
    """Return one dict per GPU: vendor, index, name, total/free MiB and compute cap."""
    gpus: list[dict] = []
    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout=5,
    )
    if query is not None and query.returncode == 0 and query.stdout.strip():
        for line in query.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            try:
                idx = int(float(parts[0]))
                total_mib = float(parts[2])
                free_mib = float(parts[3])
                cc = float(parts[4])
            except ValueError:
                continue
            gpus.append(
                {
                    "vendor": "nvidia",
                    "index": idx,
                    "name": parts[1],
                    "total_mib": total_mib,
                    "free_mib": free_mib,
                    "vram_gib": round(total_mib / 1024.0, 2),
                    "free_gib": round(free_mib / 1024.0, 2),
                    "compute_cap": cc,
                }
            )
        if gpus:
            return gpus

    # AMD fallback: rocm-smi JSON is best; plain text is enough to identify the card.
    rocm = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"], timeout=5)
    if rocm is not None and rocm.returncode == 0 and rocm.stdout.strip():
        try:
            doc = json.loads(rocm.stdout)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            idx = 0
            for key, value in doc.items():
                if not isinstance(value, dict):
                    continue
                card = None
                for k, v in value.items():
                    if "Card series" in k or "Card Series" in k or k.lower() == "card_name":
                        card = str(v)
                if card is None:
                    continue
                total_b = None
                free_b = None
                for k, v in value.items():
                    kl = str(k).lower()
                    try:
                        n = float(v)
                    except (TypeError, ValueError):
                        continue
                    if "vram total" in kl:
                        total_b = n
                    elif "vram used" in kl:
                        pass
                    elif "vram free" in kl:
                        free_b = n
                total_mib = (total_b / MIB) if total_b else 0.0
                free_mib = (free_b / MIB) if free_b else 0.0
                # rocm-smi reports VRAM in bytes on most versions; some report MiB.
                if total_b and total_b < 1024 * 1024:
                    total_mib = total_b
                if free_b and free_b < 1024 * 1024:
                    free_mib = free_b
                gpus.append(
                    {
                        "vendor": "amd",
                        "index": idx,
                        "name": card,
                        "total_mib": total_mib,
                        "free_mib": free_mib,
                        "vram_gib": round(total_mib / 1024.0, 2),
                        "free_gib": round(free_mib / 1024.0, 2),
                        "compute_cap": 0.0,
                    }
                )
                idx += 1
            if gpus:
                return gpus

    # Last resort: report a card name but no VRAM rather than pretending it is CUDA.
    for cmd in (["rocminfo"], ["rocm-smi", "--showproductname"]):
        proc = _run(cmd, timeout=5)
        if proc is None or proc.returncode != 0:
            continue
        text = proc.stdout + "\n" + proc.stderr
        m = re.search(r"gfx\d{3,4}", text)
        name_match = re.search(r"(Radeon[^\n]*|Instinct[^\n]*|AMD[^\n]*)", text)
        if m or name_match:
            gpus.append(
                {
                    "vendor": "amd",
                    "index": 0,
                    "name": name_match.group(1).strip() if name_match else f"AMD GPU ({m.group(0)})",
                    "total_mib": 0.0,
                    "free_mib": 0.0,
                    "vram_gib": 0.0,
                    "free_gib": 0.0,
                    "compute_cap": 0.0,
                }
            )
            return gpus
    return gpus


def primary_gpu(gpus: list[dict] | None = None) -> dict | None:
    gpus = detect_gpus() if gpus is None else gpus
    return gpus[0] if gpus else None


def wddm_headroom_mib() -> int:
    """The generic Windows desktop/WDDM safety margin used in the UI sidebar."""
    return 1024 if IS_WIN else 0


def wddm_note() -> str:
    if IS_WIN:
        return (
            "Windows WDDM reserves some VRAM for the desktop and other apps; "
            "the sidebar keeps a 1,024 MiB safety floor unless you change it."
        )
    return ""


# ----------------------------------------------------------------------------------------------------------------
# CPU / RAM
# ----------------------------------------------------------------------------------------------------------------

def detect_cpu() -> dict:
    name = ""
    flags = ""
    if IS_LINUX:
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
            if m:
                name = m.group(1).strip()
            m = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
            if m:
                flags = m.group(1)
        except OSError:
            pass
    if not name and IS_WIN:
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    if not name:
        name = platform.processor() or platform.machine() or "unknown CPU"
    flag_set = set(flags.split()) if flags else set()
    return {
        "name": name,
        "logical_cpus": os.cpu_count() or 0,
        "avx2": True if "avx2" in flag_set else (False if flags else None),
        "avx512": True if any("avx512" in f for f in flag_set) else (False if flags else None),
        "flags_note": "" if flags else "CPU flags are not exposed by this OS; AVX support is unknown.",
    }


def detect_ram() -> dict:
    """Return total/available RAM in GiB, using psutil when present and OS APIs otherwise."""
    total_bytes = 0
    avail_bytes = 0
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        total_bytes = int(vm.total)
        avail_bytes = int(vm.available)
    except Exception:
        if IS_WIN:
            try:
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = MEMORYSTATUSEX()
                status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    total_bytes = int(status.ullTotalPhys)
                    avail_bytes = int(status.ullAvailPhys)
            except Exception:
                pass
        elif IS_LINUX:
            try:
                text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
                m = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.M)
                if m:
                    total_bytes = int(m.group(1)) * 1024
                m = re.search(r"^MemAvailable:\s+(\d+)\s+kB", text, re.M)
                if m:
                    avail_bytes = int(m.group(1)) * 1024
            except OSError:
                pass
    return {
        "total_bytes": total_bytes,
        "available_bytes": avail_bytes,
        "total_gib": round(total_bytes / GIB, 2),
        "available_gib": round(avail_bytes / GIB, 2),
        "source": "psutil" if total_bytes else "os",
    }


# ----------------------------------------------------------------------------------------------------------------
# Drives, filesystems, physical disks
# ----------------------------------------------------------------------------------------------------------------

def _win_volume_info(root: str) -> tuple[str, str]:
    """Return (volume_label, filesystem_name) for a Windows root like ``D:\\``."""
    try:
        kernel32 = ctypes.windll.kernel32
        vol_name = ctypes.create_unicode_buffer(261)
        fs_name = ctypes.create_unicode_buffer(261)
        serial = ctypes.c_ulong()
        max_component = ctypes.c_ulong()
        flags = ctypes.c_ulong()
        ok = kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(root),
            vol_name,
            len(vol_name),
            ctypes.byref(serial),
            ctypes.byref(max_component),
            ctypes.byref(flags),
            fs_name,
            len(fs_name),
        )
        if ok:
            return vol_name.value, fs_name.value
    except Exception:
        pass
    return "", ""


def list_drives() -> list[dict]:
    """Mounted filesystems with total/free bytes and filesystem type."""
    drives: list[dict] = []
    if IS_WIN:
        mask = ctypes.windll.kernel32.GetLogicalDrives() if hasattr(ctypes, "windll") else 0
        letters = [chr(ord("A") + i) for i in range(26) if mask & (1 << i)]
        for letter in letters:
            root = f"{letter}:\\"
            if not os.path.exists(root):
                continue
            try:
                usage = shutil.disk_usage(root)
            except OSError:
                continue
            label, fs = _win_volume_info(root)
            # Only fixed/removable local roots are useful; network/optical roots show 0 free.
            if usage.total <= 0:
                continue
            drives.append(
                {
                    "device": f"{letter}:",
                    "mount": root,
                    "fstype": fs or "unknown",
                    "label": label,
                    "total_bytes": int(usage.total),
                    "free_bytes": int(usage.free),
                }
            )
        return drives

    # POSIX: prefer psutil partitions when available, otherwise /proc/mounts.
    parts = []
    try:
        import psutil  # type: ignore

        parts = list(psutil.disk_partitions(all=False))
    except Exception:
        parts = []
    if not parts and Path("/proc/mounts").exists():
        try:
            for line in Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines():
                fields = line.split()
                if len(fields) >= 3:
                    parts.append(
                        type(
                            "Part",
                            (),
                            {"device": fields[0], "mountpoint": fields[1], "fstype": fields[2]},
                        )()
                    )
        except OSError:
            parts = []
    seen: set[str] = set()
    for part in parts:
        mount = str(getattr(part, "mountpoint", ""))
        if not mount or mount in seen:
            continue
        # Keep local filesystems; skip pseudo-filesystems that cannot hold a model.
        fstype = str(getattr(part, "fstype", "unknown"))
        if fstype in {"proc", "sysfs", "devtmpfs", "devpts", "cgroup", "cgroup2", "securityfs",
                      "debugfs", "tracefs", "pstore", "bpf", "mqueue", "hugetlbfs", "configfs",
                      "fusectl", "binfmt_misc", "autofs", "rpc_pipefs"}:
            continue
        try:
            usage = shutil.disk_usage(mount)
        except OSError:
            continue
        if usage.total <= 0:
            continue
        seen.add(mount)
        drives.append(
            {
                "device": str(getattr(part, "device", "")),
                "mount": mount,
                "fstype": fstype,
                "label": "",
                "total_bytes": int(usage.total),
                "free_bytes": int(usage.free),
            }
        )
    return drives


def physical_disk_map() -> dict[str, str]:
    """Map mounted roots / drive letters to a stable physical disk id.

    Windows uses ``Get-Partition`` + ``Get-PhysicalDisk`` via PowerShell; Linux uses
    ``lsblk``.  When the mapping cannot be read this returns ``{}`` and callers fall
    back to comparing mount roots (so the guard only ever warns, never crashes).
    """
    mapping: dict[str, str] = {}
    if IS_WIN:
        script = (
            "$rows = @(); "
            "$disks = @{}; "
            "try { Get-PhysicalDisk | ForEach-Object { $disks[[int]$_.DeviceId] = "
            "([string]$_.SerialNumber + '|' + [string]$_.FriendlyName) } } catch {}; "
            "try { Get-Partition | Where-Object { $_.DriveLetter } | ForEach-Object { "
            "$di = [int]$_.DiskNumber; "
            "$id = if ($disks.ContainsKey($di) -and $disks[$di] -and $disks[$di] -ne '|') { $disks[$di] } else { 'disk' + $di }; "
            "$rows += [pscustomobject]@{ letter = ([string]$_.DriveLetter + ':'); disk = $id } } } catch {}; "
            "if ($rows.Count -gt 0) { $rows | ConvertTo-Json -Compress }"
        )
        doc = _json_powershell(script, timeout=8.0)
        if isinstance(doc, dict):
            doc = [doc]
        if isinstance(doc, list):
            for row in doc:
                if isinstance(row, dict) and row.get("letter") and row.get("disk"):
                    mapping[str(row["letter"]).upper()] = str(row["disk"])
        return mapping

    lsblk = _run(["lsblk", "-J", "-o", "NAME,MOUNTPOINT,PKNAME,TYPE"], timeout=5)
    if lsblk is not None and lsblk.returncode == 0:
        try:
            doc = json.loads(lsblk.stdout)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            def walk(dev: dict, parent: str = "") -> None:
                name = str(dev.get("name", ""))
                pkn = str(dev.get("pkname", "") or parent)
                mount = str(dev.get("mountpoint", "") or "")
                if mount:
                    mapping[mount] = pkn or name
                for child in dev.get("children") or []:
                    if isinstance(child, dict):
                        walk(child, pkn or name)

            for dev in doc.get("blockdevices") or []:
                if isinstance(dev, dict):
                    walk(dev)
            if mapping:
                return mapping
    return mapping


def mounted_root_for_path(path: str | os.PathLike[str]) -> str:
    """The longest mounted root (drive root or POSIX mount point) containing ``path``."""
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError:
        p = p.absolute()
    # Walk ancestors looking for an existing mount point / drive root.
    probe = p
    while True:
        if IS_WIN:
            s = str(probe)
            if len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/"):
                return s[:2].upper() + ":\\"
        else:
            if probe == Path(probe.anchor) or probe.exists() and probe.is_mount():
                return str(probe)
        if probe.parent == probe:
            break
        probe = probe.parent
    return p.anchor or str(p.parent)


def disk_id_for_path(path: str | os.PathLike[str], mapping: dict[str, str] | None = None) -> str:
    """Return a physical-disk id for ``path`` using ``mapping`` or the live probe."""
    mapping = physical_disk_map() if mapping is None else mapping
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError:
        p = p.absolute()
    text = str(p)
    # Longest matching key wins (Windows keys are drive letters; POSIX keys are mounts).
    best = ""
    best_id = ""
    text_upper = text.upper()
    for key, value in mapping.items():
        key_s = str(key)
        if IS_WIN:
            norm = key_s.upper().rstrip("\\/")
            if not norm.endswith(":"):
                norm += ":"
            matches = text_upper.startswith(norm + "\\") or text_upper.startswith(norm + "/") or text_upper.startswith(norm)
            compare_len = len(norm)
        else:
            norm = key_s.rstrip("/") or "/"
            matches = text == norm or text.startswith(norm + "/")
            compare_len = len(norm)
        if matches and compare_len > len(best):
            best = norm
            best_id = str(value)
    if best_id:
        return best_id
    root = mounted_root_for_path(p)
    return mapping.get(root, root)


def same_physical_disk(
    path1: str | os.PathLike[str],
    path2: str | os.PathLike[str],
    mapping: dict[str, str] | None = None,
) -> bool:
    """True when both paths resolve to the same physical disk.

    ``mapping`` is injectable for tests: e.g. ``{"D:": "disk0", "E:": "disk0"}``.
    Unknown mappings fall back to comparing their mounted roots, which gives a safe
    (possibly conservative) warning rather than a false "different disk".
    """
    id1 = disk_id_for_path(path1, mapping)
    id2 = disk_id_for_path(path2, mapping)
    return bool(id1) and id1 == id2


# ----------------------------------------------------------------------------------------------------------------
# Linux O_DIRECT mount check
# ----------------------------------------------------------------------------------------------------------------

def inspect_odirect_mounts() -> list[dict]:
    """Parse /proc/mounts into {device, mount, fstype, odirect_ok, reason} rows."""
    if not IS_LINUX:
        return []
    rows: list[dict] = []
    try:
        lines = Path("/proc/mounts").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        device, mount, fstype = fields[0], fields[1].replace("\\040", " "), fields[2]
        reason = ""
        if fstype in ODIRECT_UNSUPPORTED:
            reason = f"filesystem '{fstype}' usually refuses O_DIRECT with EINVAL"
        elif mount.startswith("/mnt/") and ("wsl" in Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
                                            if Path("/proc/version").exists() else False):
            reason = "WSL /mnt/* mounts are 9p/drvfs and often refuse O_DIRECT"
        rows.append(
            {
                "device": device,
                "mount": mount,
                "fstype": fstype,
                "odirect_ok": not reason,
                "reason": reason,
            }
        )
    return rows


def odirect_warning_for_path(
    path: str | os.PathLike[str], mounts: list[dict] | None = None
) -> str | None:
    """Return a one-line warning when ``path`` sits on a mount that refuses O_DIRECT."""
    if not IS_LINUX:
        return None
    mounts = inspect_odirect_mounts() if mounts is None else mounts
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError:
        p = p.absolute()
    text = str(p).replace("\\", "/")
    best: dict | None = None
    for row in mounts:
        mount = str(row.get("mount", "")).replace("\\", "/")
        if not mount:
            continue
        if text == mount or text.startswith(mount.rstrip("/") + "/"):
            if best is None or len(mount) > len(str(best.get("mount", "")).replace("\\", "/")):
                best = row
    if best is None:
        return None
    if best.get("odirect_ok", True):
        return None
    reason = best.get("reason") or "this mount may not support O_DIRECT"
    return (
        f"O_DIRECT caution: {p} is on {best.get('fstype')} mounted at {best.get('mount')}: {reason}. "
        "Put banks/packs on a local ext4/xfs/NVMe path instead."
    )


# ----------------------------------------------------------------------------------------------------------------
# Cloud-sync / Windows MAX_PATH
# ----------------------------------------------------------------------------------------------------------------

_CLOUD_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud drive")


def cloud_sync_warnings(paths: list[str | os.PathLike[str]] | None = None) -> list[str]:
    """Warn when models, packs, or banks live under a cloud-sync folder."""
    warnings: list[str] = []
    seen: set[str] = set()
    candidates = [str(p) for p in (paths or []) if p]
    for env in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        value = os.environ.get(env)
        if value:
            candidates.append(value)
    for p in paths or []:
        candidates.append(str(p))
    for candidate in candidates:
        low = candidate.casefold()
        for marker in _CLOUD_MARKERS:
            if marker in low and candidate not in seen:
                seen.add(candidate)
                warnings.append(
                    f"Cloud-sync path detected ({marker.title()}): {candidate}. "
                    "Sync clients lock/upload files and can break multi-GB banks and long reads; "
                    "use a local non-synced folder."
                )
                break
    return warnings


def max_path_warning(path: str | os.PathLike[str]) -> str | None:
    if not IS_WIN:
        return None
    text = os.path.abspath(str(path))
    if len(text) >= 240:
        return (
            f"Path length is {len(text)} characters (Windows limit is 260): {text}. "
            "Move models/packs to a shorter drive root (for example D:\\models\\...)."
        )
    return None


# ----------------------------------------------------------------------------------------------------------------
# One-call probe
# ----------------------------------------------------------------------------------------------------------------

def collect_probe(root: str | os.PathLike[str] | None = None) -> dict:
    gpus = detect_gpus()
    cpu = detect_cpu()
    ram = detect_ram()
    drives = list_drives()
    physical = physical_disk_map()
    odirect = inspect_odirect_mounts() if IS_LINUX else []
    warnings: list[str] = []
    if IS_WIN:
        warnings.append(wddm_note())
    if IS_LINUX:
        for row in odirect:
            if not row.get("odirect_ok", True):
                warnings.append(
                    f"Mount {row['mount']} ({row['fstype']}) may refuse O_DIRECT: {row['reason']}"
                )
    if gpus:
        for gpu in gpus:
            if gpu.get("vendor") == "nvidia" and gpu.get("compute_cap", 0) >= 12.0:
                # The exact CUDA check lives in toolchain.py; this is the UI hint.
                pass
    paths = [root] if root else []
    warnings.extend(cloud_sync_warnings(paths))
    mp = max_path_warning(root) if root else None
    if mp:
        warnings.append(mp)
    return {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "windows": IS_WIN,
        "gpus": gpus,
        "cpu": cpu,
        "ram": ram,
        "drives": drives,
        "physical_disks": physical,
        "odirect_mounts": odirect,
        "wddm_headroom_mib": wddm_headroom_mib(),
        "wddm_note": wddm_note(),
        "warnings": [w for w in warnings if w],
    }
