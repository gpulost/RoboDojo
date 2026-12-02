import tempfile
from pathlib import Path
from unittest.mock import patch
import os
import pytest
from robodojo_runtime.startup_deep_profile import _temporary_timing


def test_restores_original_and_inherited_methods_on_error():
    class Base:
        def read(self,x):return x+1
    class Derived(Base):pass
    original=Base.read
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{'ROBODOJO_PERF_TRACE_DIR':directory}):
        with pytest.raises(ValueError,match='original'):
            with _temporary_timing([(Derived,'read','derived'),(Base,'read','base')]):
                assert Derived().read(3)==4
                raise ValueError('original')
        assert Base.read is original
        assert 'read' not in Derived.__dict__
        assert Derived().read(3)==4
        assert list(Path(directory).glob('phase-*.jsonl'))
