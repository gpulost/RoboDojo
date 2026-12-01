# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Bind a shared-world Isaac worker to its CUDA assignment before starting Kit."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

_GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_NVIDIA_INFO = Path("/proc/driver/nvidia/gpus")
_DEV = Path("/dev")
_READ_WRITE = (1 << 1) | (1 << 2)
_MAKE_CHAR = 1 << 6


@dataclass(frozen=True)
class GPUIdentity:
    pci: str
    uuid: str


def _cuda_device() -> GPUIdentity:
    driver = ctypes.CDLL("libcuda.so.1")

    def check(function, *args):
        status = getattr(driver, function)(*args)
        if status:
            raise RuntimeError(f"{function} returned CUDA error {status}")

    count, device = ctypes.c_int(), ctypes.c_int()
    bus, raw_uuid = ctypes.create_string_buffer(32), (ctypes.c_ubyte * 16)()
    check("cuInit", 0)
    check("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError(f"Expected one visible CUDA GPU, found {count.value}")
    check("cuDeviceGet", ctypes.byref(device), 0)
    check("cuDeviceGetPCIBusId", bus, len(bus), device)
    check("cuDeviceGetUuid", ctypes.byref(raw_uuid), device)
    return GPUIdentity(bus.value.decode().lower(), f"GPU-{UUID(bytes=bytes(raw_uuid))}")


def _probe_cuda(selector: str | None) -> GPUIdentity:
    # Use the allocator's original ordinal/order in a fresh process. CUDA
    # enumeration opens device FDs, so the Isaac process initializes separately.
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Cannot resolve shared-world CUDA_VISIBLE_DEVICES={selector!r}: "
            f"{result.stderr.strip()}"
        )
    return GPUIdentity(**json.loads(result.stdout))


def _nvidia_info(pci: str) -> dict[str, str]:
    info = (_NVIDIA_INFO / pci / "information").read_text().splitlines()
    fields = {}
    for line in info:
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def _nvml_pci(selector: str | None) -> str | None:
    if not selector or not _GPU_UUID.fullmatch(selector):
        return None
    # Some hosts expose a different UUID through NVML and the Linux NVIDIA
    # driver than through CUDA and Vulkan. Map the Linux/NVML UUID by PCI.
    matches = [
        gpu.name for gpu in _NVIDIA_INFO.iterdir()
        if _nvidia_info(gpu.name).get("GPU UUID", "").lower() == selector.lower()
    ]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple NVIDIA PCI devices match {selector}")
    return next(iter(matches), None)


def _nvidia_icd() -> str:
    configured = os.environ.get("VK_DRIVER_FILES") or os.environ.get("VK_ICD_FILENAMES", "")
    defaults = ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json")
    for entry in (*configured.split(os.pathsep), *defaults):
        if entry and (path := Path(entry)).is_file():
            icd = json.loads(path.read_text()).get("ICD", {})
            if "nvidia" in icd.get("library_path", "").lower():
                return str(path.resolve())
    raise RuntimeError("Shared-world Kit requires an NVIDIA Vulkan ICD manifest")


def _gpu_nodes(pci: str) -> set[int]:
    minor = int(_nvidia_info(pci)["Device Minor"])
    node = _DEV / f"nvidia{minor}"
    expected = os.makedev(195, minor)
    if (info := node.stat()).st_rdev != expected or not stat.S_ISCHR(info.st_mode):
        raise RuntimeError(f"{node} does not match the NVIDIA device for {pci}")
    nodes = {expected}
    for entry in (_DEV / "dri").glob("*"):
        if (Path("/sys/class/drm") / entry.name / "device").resolve().name == pci:
            info = entry.stat()
            if stat.S_ISCHR(info.st_mode) and os.major(info.st_rdev) == 226:
                nodes.add(info.st_rdev)
    return nodes


def _is_gpu_node(info: os.stat_result) -> bool:
    if not stat.S_ISCHR(info.st_mode):
        return False
    major, minor = os.major(info.st_rdev), os.minor(info.st_rdev)
    return major == 226 or (major == 195 and minor < 254)


def _paths_for_filter(nodes: set[int]) -> tuple[list[Path], list[Path]]:
    paths = [path for path in Path("/").iterdir() if path != _DEV]
    paths.extend(path for path in _DEV.iterdir() if path.name != "dri")
    paths.extend((_DEV / "dri").glob("*"))
    allowed, denied = [], []
    for path in paths:
        info = path.lstat()
        if _is_gpu_node(info) and info.st_rdev not in nodes:
            denied.append(path)
        elif stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) or stat.S_ISCHR(info.st_mode):
            allowed.append(path)
    return allowed, denied


def _check_filter(nodes: set[int], denied: list[Path]) -> None:
    for fd in Path("/proc/self/fd").iterdir():
        try:
            info = fd.stat()
        except FileNotFoundError:
            continue
        if _is_gpu_node(info) and info.st_rdev not in nodes:
            raise RuntimeError(f"Isaac worker inherited an off-assignment GPU descriptor {fd}")
    for path in denied:
        for mode in (os.O_RDONLY, os.O_RDWR):
            try:
                fd = os.open(path, mode | os.O_CLOEXEC)
            except PermissionError:
                continue
            os.close(fd)
            raise RuntimeError(f"Off-assignment GPU node remains accessible: {path}")


def _restrict_device_opens(allowed: list[Path]) -> None:
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("Shared-world Kit device isolation requires Linux Landlock")

    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def syscall(number, *args):
        result = libc.syscall(number, *args)
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"Landlock syscall {number}: {os.strerror(err)}")
        return result

    # Landlock ABI 1 handles read/write opens and creation of character devices.
    syscall(444, 0, 0, 1)
    ruleset = Ruleset(_READ_WRITE | _MAKE_CHAR)
    ruleset_fd = syscall(444, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
    try:
        for path in allowed:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                rule = PathBeneath(_READ_WRITE, fd)
                syscall(445, ruleset_fd, 1, ctypes.byref(rule), 0)
            finally:
                os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        syscall(446, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)


def bind_shared_gpu(expected: GPUIdentity | None = None) -> GPUIdentity:
    """Constrain the owned worker, or verify the warm candidate's inherited binding."""
    icd = _nvidia_icd()
    live = expected is None
    if live:
        selector = os.environ.get("CUDA_VISIBLE_DEVICES")
        if selector is not None and not (
            (selector.isascii() and selector.isdecimal()) or _GPU_UUID.fullmatch(selector)
        ):
            raise ValueError("shared_world requires one CUDA ordinal or full GPU UUID")
        pci = _nvml_pci(selector)
        if pci is None:
            expected = _probe_cuda(selector)
            pci = expected.pci
    else:
        pci = expected.pci
    nodes = _gpu_nodes(pci)
    allowed, denied = _paths_for_filter(nodes)
    if live:
        _restrict_device_opens(allowed)
    _check_filter(nodes, denied)

    # CUDA enumerates the remaining device as 0 after filtering. A CUDA UUID
    # can differ from NVML's UUID, which PyTorch uses for its device count.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    actual = _cuda_device()
    if actual.pci != pci or (expected is not None and actual != expected):
        raise RuntimeError(f"Expected shared-world GPU {expected or pci}, resolved {actual}")
    os.environ["VK_DRIVER_FILES"] = icd
    os.environ["VK_ICD_FILENAMES"] = icd
    os.environ.pop("VK_ADD_DRIVER_FILES", None)
    print(f"[RoboDojo GPU] pid={os.getpid()} CUDA local 0 {actual.pci} {actual.uuid}", flush=True)
    return actual


if __name__ == "__main__":
    print(json.dumps(vars(_cuda_device())))
