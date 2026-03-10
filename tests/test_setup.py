"""Tests for the apo-protein MD setup pipeline."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import setup_md


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_output(tmp_path):
    """Provide a temporary output directory."""
    return str(tmp_path / "md_run")


@pytest.fixture
def output_dir_with_mdps(tmp_path):
    """Create a temp dir and write MDP files into it."""
    d = str(tmp_path / "mdp_test")
    os.makedirs(d, exist_ok=True)
    setup_md.write_mdp_files(d)
    return d


# ---------------------------------------------------------------------------
# Test MDP file generation
# ---------------------------------------------------------------------------

class TestMDPFiles:
    """Test that MDP files are generated with correct parameters."""

    def test_all_mdp_files_created(self, output_dir_with_mdps):
        expected = {"em.mdp", "nvt.mdp", "npt.mdp", "prod.mdp"}
        actual = {f for f in os.listdir(output_dir_with_mdps) if f.endswith(".mdp")}
        assert actual == expected

    def test_em_mdp_parameters(self, output_dir_with_mdps):
        content = Path(output_dir_with_mdps, "em.mdp").read_text()
        assert "integrator" in content
        assert "steep" in content
        assert "nsteps" in content
        assert "50000" in content
        assert "Verlet" in content

    def test_nvt_mdp_parameters(self, output_dir_with_mdps):
        content = Path(output_dir_with_mdps, "nvt.mdp").read_text()
        assert "integrator" in content
        assert "md" in content
        assert "V-rescale" in content
        assert "300" in content
        assert "50000" in content  # 100 ps at 2 fs
        assert "dt" in content
        assert "0.002" in content
        assert "pcoupl" in content

    def test_npt_mdp_parameters(self, output_dir_with_mdps):
        content = Path(output_dir_with_mdps, "npt.mdp").read_text()
        assert "Parrinello-Rahman" in content
        assert "500000" in content  # 1 ns at 2 fs
        assert "V-rescale" in content
        assert "300" in content

    def test_prod_mdp_parameters(self, output_dir_with_mdps):
        content = Path(output_dir_with_mdps, "prod.mdp").read_text()
        assert "5000000" in content  # 10 ns at 2 fs
        assert "0.002" in content  # 2 fs timestep
        assert "Parrinello-Rahman" in content
        assert "V-rescale" in content

    def test_write_mdp_returns_paths(self, tmp_path):
        d = str(tmp_path / "mdp_ret")
        os.makedirs(d)
        paths = setup_md.write_mdp_files(d)
        assert set(paths.keys()) == {"em.mdp", "nvt.mdp", "npt.mdp", "prod.mdp"}
        for name, path in paths.items():
            assert os.path.isfile(path)


# ---------------------------------------------------------------------------
# Test tleap subprocess (mocked)
# ---------------------------------------------------------------------------

class TestTleap:
    """Test tleap invocation with mocked subprocess."""

    def test_tleap_generates_correct_input(self, tmp_path):
        output_dir = str(tmp_path / "tleap_test")
        os.makedirs(output_dir)

        fake_pdb = str(tmp_path / "test.pdb")
        Path(fake_pdb).write_text("ATOM      1  N   ALA A   1\n")

        with mock.patch("subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0,
                stdout="tleap finished successfully",
                stderr="",
            )

            prmtop, inpcrd = setup_md.run_tleap(
                fake_pdb, output_dir, box_padding=12.0
            )

            # Verify subprocess was called with tleap
            mock_run.assert_called_once()
            call_args = mock_run.call_args
            assert call_args[0][0][0] == setup_md.TLEAP_BIN
            assert "-f" in call_args[0][0]

            # Verify tleap input file was written
            tleap_in = Path(output_dir, "tleap.in").read_text()
            assert "ff14SB" in tleap_in
            assert "TIP3PBOX" in tleap_in
            assert "12.0" in tleap_in
            assert "addions" in tleap_in
            assert "saveamberparm" in tleap_in

    def test_tleap_returns_expected_paths(self, tmp_path):
        output_dir = str(tmp_path / "tleap_paths")
        os.makedirs(output_dir)

        fake_pdb = str(tmp_path / "test.pdb")
        Path(fake_pdb).write_text("ATOM      1  N   ALA A   1\n")

        with mock.patch("subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0, stdout="ok", stderr=""
            )

            prmtop, inpcrd = setup_md.run_tleap(fake_pdb, output_dir)

            assert prmtop.endswith("system.prmtop")
            assert inpcrd.endswith("system.inpcrd")

    def test_tleap_failure_raises(self, tmp_path):
        output_dir = str(tmp_path / "tleap_fail")
        os.makedirs(output_dir)

        fake_pdb = str(tmp_path / "test.pdb")
        Path(fake_pdb).write_text("ATOM      1  N   ALA A   1\n")

        with mock.patch("subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=1, stdout="", stderr="Error in tleap"
            )
            with pytest.raises(RuntimeError, match="tleap failed"):
                setup_md.run_tleap(fake_pdb, output_dir)

    def test_tleap_custom_padding(self, tmp_path):
        output_dir = str(tmp_path / "tleap_pad")
        os.makedirs(output_dir)

        fake_pdb = str(tmp_path / "test.pdb")
        Path(fake_pdb).write_text("ATOM      1  N   ALA A   1\n")

        with mock.patch("subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0, stdout="ok", stderr=""
            )

            setup_md.run_tleap(fake_pdb, output_dir, box_padding=15.0)

            tleap_in = Path(output_dir, "tleap.in").read_text()
            assert "15.0" in tleap_in


# ---------------------------------------------------------------------------
# Test manifest JSON
# ---------------------------------------------------------------------------

class TestManifest:
    """Test manifest.json generation and structure."""

    def test_manifest_structure(self, tmp_path):
        output_dir = str(tmp_path / "manifest_test")
        os.makedirs(output_dir)

        files = {
            "fixed_pdb": "/tmp/fixed.pdb",
            "prmtop": "/tmp/system.prmtop",
            "gromacs_top": "/tmp/system.top",
        }

        manifest_path = setup_md.write_manifest(
            output_dir, "input.pdb", 12.0, "gromacs", files
        )

        assert os.path.isfile(manifest_path)
        with open(manifest_path) as f:
            data = json.load(f)

        assert "pipeline" in data
        assert "timestamp" in data
        assert "parameters" in data
        assert "files" in data

    def test_manifest_parameters(self, tmp_path):
        output_dir = str(tmp_path / "manifest_params")
        os.makedirs(output_dir)

        manifest_path = setup_md.write_manifest(
            output_dir, "test.pdb", 14.0, "gromacs", {}
        )

        with open(manifest_path) as f:
            data = json.load(f)

        params = data["parameters"]
        assert params["box_padding_angstrom"] == 14.0
        assert params["engine"] == "gromacs"
        assert params["forcefield"] == "ff14SB"
        assert params["water_model"] == "TIP3P"
        assert params["ph"] == 7.4

    def test_manifest_timestamp_is_iso(self, tmp_path):
        output_dir = str(tmp_path / "manifest_ts")
        os.makedirs(output_dir)

        manifest_path = setup_md.write_manifest(
            output_dir, "test.pdb", 12.0, "gromacs", {}
        )

        with open(manifest_path) as f:
            data = json.load(f)

        # Should be parseable as ISO 8601
        from datetime import datetime
        ts = datetime.fromisoformat(data["timestamp"])
        assert ts is not None

    def test_manifest_files_included(self, tmp_path):
        output_dir = str(tmp_path / "manifest_files")
        os.makedirs(output_dir)

        files = {"a": "/path/a", "b": "/path/b"}
        manifest_path = setup_md.write_manifest(
            output_dir, "test.pdb", 12.0, "gromacs", files
        )

        with open(manifest_path) as f:
            data = json.load(f)

        assert data["files"] == files


# ---------------------------------------------------------------------------
# Test run.sh generation
# ---------------------------------------------------------------------------

class TestRunScript:
    """Test run.sh script generation."""

    def test_run_sh_created(self, tmp_path):
        d = str(tmp_path / "runsh")
        os.makedirs(d)
        path = setup_md.write_run_script(d)
        assert os.path.isfile(path)

    def test_run_sh_executable(self, tmp_path):
        d = str(tmp_path / "runsh_exec")
        os.makedirs(d)
        path = setup_md.write_run_script(d)
        assert os.access(path, os.X_OK)

    def test_run_sh_contains_stages(self, tmp_path):
        d = str(tmp_path / "runsh_stages")
        os.makedirs(d)
        path = setup_md.write_run_script(d)
        content = Path(path).read_text()

        assert "em.mdp" in content
        assert "nvt.mdp" in content
        assert "npt.mdp" in content
        assert "prod.mdp" in content
        assert "grompp" in content
        assert "mdrun" in content
        assert "-ntmpi 1" in content
        assert "-ntomp 8" in content
        assert "-gpu_id 0" in content

    def test_run_sh_uses_custom_gmx(self, tmp_path):
        d = str(tmp_path / "runsh_gmx")
        os.makedirs(d)
        path = setup_md.write_run_script(d, gmx_bin="/custom/gmx")
        content = Path(path).read_text()
        assert "/custom/gmx" in content


# ---------------------------------------------------------------------------
# Test CLI argument parsing
# ---------------------------------------------------------------------------

class TestCLIParsing:
    """Test argparse CLI argument parsing."""

    def test_basic_args(self):
        args = setup_md.parse_args(["input.pdb"])
        assert args.input_pdb == "input.pdb"
        assert args.output == "md_run"
        assert args.box_padding == 12.0
        assert args.engine == "gromacs"

    def test_custom_output(self):
        args = setup_md.parse_args(["input.pdb", "--output", "my_run"])
        assert args.output == "my_run"

    def test_short_output_flag(self):
        args = setup_md.parse_args(["input.pdb", "-o", "my_run"])
        assert args.output == "my_run"

    def test_custom_padding(self):
        args = setup_md.parse_args(["input.pdb", "--box-padding", "15.0"])
        assert args.box_padding == 15.0

    def test_engine_choice(self):
        args = setup_md.parse_args(["input.pdb", "--engine", "gromacs"])
        assert args.engine == "gromacs"

    def test_invalid_engine_rejected(self):
        with pytest.raises(SystemExit):
            setup_md.parse_args(["input.pdb", "--engine", "namd"])

    def test_all_args_combined(self):
        args = setup_md.parse_args([
            "protein.pdb",
            "--output", "out/",
            "--box-padding", "10.0",
            "--engine", "gromacs",
        ])
        assert args.input_pdb == "protein.pdb"
        assert args.output == "out/"
        assert args.box_padding == 10.0
        assert args.engine == "gromacs"

    def test_missing_input_raises(self):
        with pytest.raises(SystemExit):
            setup_md.parse_args([])
