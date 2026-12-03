"""Unrelated regression tests use explicit fake FK, never a hardware backend."""
import pytest

from real_bc import train, z_floor
from real_bc.tests.synthetic import ConstantFK


@pytest.fixture(autouse=True)
def mock_default_fk(monkeypatch):
    monkeypatch.setattr(train, "load_piper_fk", ConstantFK)
    monkeypatch.setattr(z_floor, "load_piper_fk", ConstantFK)


@pytest.fixture
def assumed_gate_for_unrelated_test(tmp_path, monkeypatch):
    """Explicit boundary stub for pre-existing FP/control tests, not gate tests.

    Those fixtures intentionally use nonphysical geometry. Real gate behavior,
    retry files and prevention of robot construction have separate tests.
    """
    from real_bc import deploy_bc
    path = tmp_path/'assumed_gate.json'
    path.write_text('{"test_only":true}')
    monkeypatch.setattr(deploy_bc, 'bind_reference', lambda *args: {'test_only': True})
    def accepted(acquire, reference, output, condition, **kwargs):
        return acquire(output), {'attempts': [{}], 'accepted_attempt': 1, 'retry_count': 0, 'passed': True}
    monkeypatch.setattr(deploy_bc, 'acquire_qualified_scene', accepted)
    return path
