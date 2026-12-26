"""Small, offline contract tests. Fixture rows are disposable test inputs."""
import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

script = Path(__file__).resolve().parents[1] / "Technical/AnuData/S01/V01_validate_panel.py"
spec = importlib.util.spec_from_file_location("panel", script)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class ValidationTests(unittest.TestCase):
    def test_cik_string_dtypes(self):
        for dtype in ("object", "string"):
            df = pd.DataFrame({"cik": pd.Series(["0000012345"], dtype=dtype)})
            self.assertEqual(panel.check_cik_format(df)[0], "PASS")

    def test_invalid_identifiers(self):
        for value in ("abcdefghij", "０000000001", "1234", None, 1234567890):
            with self.subTest(value=value):
                df = pd.DataFrame({"cik": pd.Series([value], dtype=object)})
                self.assertEqual(panel.check_cik_format(df)[0], "FAIL")

    def run_fixture(self, df):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.parquet"
            df.to_parquet(base, index=False)
            with patch.object(panel, "BASE_PATH", base), \
                 patch.object(panel, "SCREEN_PATH", Path(tmp) / "absent.csv"), \
                 patch.object(panel, "REPORT_PATH", Path(tmp) / "report.csv"), \
                 contextlib.redirect_stdout(io.StringIO()):
                return panel.run()

    def test_valid_panel_allows_warnings(self):
        row = dict.fromkeys(panel.CORE_COLS, 2e6)
        self.assertEqual(self.run_fixture(pd.DataFrame([
            dict(row, cik="0000012345", fiscal_year=2020)
        ])), 0)

    def test_duplicate_firm_year_fails(self):
        row = dict.fromkeys(panel.CORE_COLS, 2e6)
        row.update(cik="0000012345", fiscal_year=2020)
        self.assertEqual(self.run_fixture(pd.DataFrame([row, row])), 1)

    def test_missing_core_column_fails(self):
        self.assertEqual(self.run_fixture(pd.DataFrame([
            {"cik": "0000012345", "fiscal_year": 2020}
        ])), 1)

    def test_no_valid_years_fails_without_idxmax_crash(self):
        self.assertEqual(self.run_fixture(pd.DataFrame([
            {"cik": "0000012345", "fiscal_year": None}
        ])), 1)

    def test_missing_keys_or_empty_fails_without_traceback(self):
        for df in (pd.DataFrame(), pd.DataFrame({"revenue": [123]})):
            self.assertEqual(self.run_fixture(df), 1)


if __name__ == "__main__":
    unittest.main()
