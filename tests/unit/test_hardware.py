"""Unit tests for hardware introspection."""

from retrieval_benchmark.utils.hardware import collect_hardware_info


def test_collect_hardware_info():
    info = collect_hardware_info()
    assert info.python_version
    assert info.cpu_count >= 1
    assert info.ram_gb > 0
    assert info.numpy_version
    d = info.to_dict()
    assert "cpu_model" in d
