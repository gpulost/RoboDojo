import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from robodojo_runtime.perf_trace import phase, traced


class PerfTraceTest(unittest.TestCase):
    def test_preserves_values_calls_and_rng(self):
        calls = []
        @traced("outer")
        def compute(value):
            calls.append(value)
            with phase("nested"):
                return value + random.random()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROBODOJO_PERF_TRACE_DIR", None)
                random.seed(1234)
                reference, next_reference = compute(10), random.random()
                os.environ["ROBODOJO_PERF_TRACE_DIR"] = directory
                random.seed(1234)
                self.assertEqual(compute(10), reference)
                self.assertEqual(random.random(), next_reference)
            self.assertEqual(calls, [10, 10])
            lines = list(Path(directory).glob("phase-*.jsonl"))[0].read_text().splitlines()
            self.assertEqual(len(lines), 1)
            result = json.loads(lines[0])
            self.assertEqual(result["outer"], "outer")
            self.assertFalse(result["failed"])
            self.assertEqual(result["phases"]["nested"]["count"], 1)
            self.assertEqual(result["phases"]["outer"]["count"], 1)

    def test_original_exception_and_unwritable_trace(self):
        @traced("outer")
        def fail():
            with phase("nested"):
                raise LookupError("original")
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"ROBODOJO_PERF_TRACE_DIR": directory}):
                with self.assertRaisesRegex(LookupError, "original"):
                    fail()
                result = json.loads(list(Path(directory).glob("phase-*.jsonl"))[0].read_text())
                self.assertTrue(result["failed"])
                os.environ["ROBODOJO_PERF_TRACE_DIR"] = str(Path(directory) / "missing")
                with self.assertRaisesRegex(LookupError, "original"):
                    fail()
                with phase("success"):
                    pass


if __name__ == "__main__":
    unittest.main()

class ProcessMemoryTraceTest(unittest.TestCase):
    def test_opt_in_records_only_memory_counters(self):
        from robodojo_runtime.perf_trace import record_process_memory
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {'ROBODOJO_PERF_MEMORY_DIR':directory}):
                record_process_memory('checkpoint')
            path=list(Path(directory).glob('memory-*.jsonl'))[0]
            row=json.loads(path.read_text())
            self.assertEqual(row['label'],'checkpoint')
            self.assertGreater(row['fields']['Rss_kib'],0)
            self.assertGreater(row['fields']['Pss_kib'],0)
            self.assertNotIn('environment',row)
