import os
import platform
import subprocess
import sys

import pytest

from robodojo_runtime import gpu_binding

GPU = gpu_binding.GPUIdentity("0000:64:00.0", "GPU-e88f3f24-9bc9-b0d1-fdce-e9e2ffd9e253")
NVML_UUID = "GPU-a00f574f-1eaa-4f1f-fdea-3e2c1dc164a5"


@pytest.mark.parametrize("selector", ["", "3,4", "-1", "GPU-not-a-uuid"])
def test_shared_binding_rejects_non_singleton_cuda_selector(monkeypatch, selector):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selector)
    monkeypatch.setattr(gpu_binding, "_nvidia_icd", lambda: "/nvidia_icd.json")
    with pytest.raises(ValueError, match="one CUDA ordinal or full GPU UUID"):
        gpu_binding.bind_shared_gpu()


@pytest.fixture
def fake_gpu(monkeypatch, tmp_path):
    gpu_dir = tmp_path / GPU.pci
    gpu_dir.mkdir()
    (gpu_dir / "information").write_text(f"GPU UUID: {NVML_UUID}\nDevice Minor: 3\n")
    monkeypatch.setattr(gpu_binding, "_NVIDIA_INFO", tmp_path)
    monkeypatch.setattr(gpu_binding, "_nvidia_icd", lambda: "/nvidia_icd.json")
    monkeypatch.setenv("VK_DRIVER_FILES", "/original.json")
    monkeypatch.setenv("VK_ICD_FILENAMES", "/original.json")

    events = []

    def select_probe(selector):
        events.append(("probe", selector))
        return GPU

    def read_cuda():
        events.append(("cuda", os.environ["CUDA_VISIBLE_DEVICES"]))
        return GPU

    def nodes(pci):
        assert pci == GPU.pci
        return {3}

    monkeypatch.setattr(gpu_binding, "_gpu_nodes", nodes)
    monkeypatch.setattr(gpu_binding, "_paths_for_filter", lambda nodes: (["assigned"], ["other"]))
    monkeypatch.setattr(gpu_binding, "_probe_cuda", select_probe)
    monkeypatch.setattr(gpu_binding, "_cuda_device", read_cuda)
    monkeypatch.setattr(
        gpu_binding, "_restrict_device_opens", lambda paths: events.append(("filter", paths))
    )
    monkeypatch.setattr(
        gpu_binding, "_check_filter", lambda nodes, paths: events.append(("check", nodes, paths))
    )
    return events


@pytest.mark.parametrize("selector", ["3", GPU.uuid, NVML_UUID])
def test_live_binding_uses_original_assignment_and_resolves_filtered_local_zero(
    monkeypatch, fake_gpu, selector,
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selector)
    monkeypatch.setenv("VK_ADD_DRIVER_FILES", "/other_icd.json")

    assert gpu_binding.bind_shared_gpu() == GPU

    probe = [] if selector == NVML_UUID else [("probe", selector)]
    assert fake_gpu == [
        *probe, ("filter", ["assigned"]), ("check", {3}, ["other"]), ("cuda", "0"),
    ]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.environ["VK_ICD_FILENAMES"] == os.environ["VK_DRIVER_FILES"] == "/nvidia_icd.json"
    assert "VK_ADD_DRIVER_FILES" not in os.environ


def test_candidate_verifies_inherited_filter_and_identity(monkeypatch, fake_gpu):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert gpu_binding.bind_shared_gpu(GPU) == GPU
    assert fake_gpu == [("check", {3}, ["other"]), ("cuda", "0")]

    wrong_gpu = gpu_binding.GPUIdentity("0000:61:00.0", GPU.uuid)
    monkeypatch.setattr(gpu_binding, "_cuda_device", lambda: wrong_gpu)
    with pytest.raises(RuntimeError, match="Expected shared-world GPU"):
        gpu_binding.bind_shared_gpu(GPU)


def test_landlock_filters_file_opens_in_child(tmp_path):
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        pytest.skip("Landlock syscall architecture unavailable")
    allowed, denied = tmp_path / "allowed", tmp_path / "denied"
    for path in (allowed, denied):
        path.touch()
    code = """
import errno
import os
from pathlib import Path
from runpy import run_path
import sys

restrict = run_path(sys.argv[1])["_restrict_device_opens"]
allowed, denied = map(Path, sys.argv[2:])
denied.read_text()
try:
    restrict([allowed])
except OSError as error:
    if error.errno in {errno.ENOSYS, errno.EOPNOTSUPP, errno.EPERM}:
        sys.exit(77)
    raise

def verify():
    allowed.write_text("ok")
    assert allowed.read_text() == "ok"
    for flags in (os.O_RDONLY, os.O_RDWR):
        try:
            os.close(os.open(denied, flags))
        except PermissionError:
            continue
        raise AssertionError(f"Landlock permitted the excluded path with flags {flags}")

verify()
pid = os.fork()
if pid == 0:
    verify()
    os._exit(0)
assert os.waitpid(pid, 0) == (pid, 0)
"""
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, gpu_binding.__file__, allowed, denied],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if run.returncode == 77:
        pytest.skip("Landlock is unavailable to this process")
    assert run.returncode == 0, run.stderr
    denied.write_text("parent still has full access")
