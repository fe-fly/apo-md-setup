#!/usr/bin/env python
"""Automated apo-protein MD simulation setup pipeline.

Usage:
    python setup_md.py input.pdb --output md_run/ --box-padding 12 --engine gromacs

Pipeline:
    1. PDBFixer  - fix structure, add hydrogens at pH 7.4
    2. tleap     - ff14SB + TIP3P water box, neutralize with ions
    3. ParmEd    - convert AMBER to GROMACS format
    4. Write MDP - standard GROMACS MDP files for EM/NVT/NPT/prod
    5. Write run.sh - sequential gmx grompp + mdrun calls
    6. Manifest  - JSON with all files, parameters, timestamps
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

try:
    from pdbfixer import PDBFixer
except ImportError:
    PDBFixer = None
    print(
        "WARNING: pdbfixer not available. Install with: "
        "conda install -c conda-forge pdbfixer",
        file=sys.stderr,
    )

try:
    from openmm.app import PDBFile
except ImportError:
    PDBFile = None
    print(
        "WARNING: openmm not available. Install with: "
        "conda install -c conda-forge openmm",
        file=sys.stderr,
    )

try:
    import parmed
except ImportError:
    parmed = None
    print(
        "WARNING: parmed not available. Install with: "
        "conda install -c conda-forge parmed",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TLEAP_BIN = os.path.expanduser("~/miniforge3/envs/AmberTools25/bin/tleap")
GMX_BIN = os.path.expanduser("~/miniforge3/envs/gromacs/bin/gmx")


# ---------------------------------------------------------------------------
# Step 1: PDBFixer
# ---------------------------------------------------------------------------

def fix_pdb(input_pdb: str, output_pdb: str, ph: float = 7.4) -> str:
    """Fix PDB structure and add hydrogens at given pH.

    Returns the path to the fixed PDB file.
    """
    if PDBFixer is None or PDBFile is None:
        raise RuntimeError(
            "pdbfixer and openmm are required for PDB fixing. "
            "Install them via conda."
        )

    fixer = PDBFixer(filename=input_pdb)
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(True)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    with open(output_pdb, "w") as f:
        PDBFile.writeFile(fixer.topology, fixer.positions, f)

    return output_pdb


# ---------------------------------------------------------------------------
# Step 2: tleap
# ---------------------------------------------------------------------------

def run_tleap(
    fixed_pdb: str,
    output_dir: str,
    box_padding: float = 12.0,
    tleap_bin: str = TLEAP_BIN,
) -> tuple:
    """Run tleap to solvate and parameterize the system.

    Returns (prmtop_path, inpcrd_path).
    """
    prmtop = os.path.join(output_dir, "system.prmtop")
    inpcrd = os.path.join(output_dir, "system.inpcrd")

    tleap_input = textwrap.dedent(f"""\
        source leaprc.protein.ff14SB
        source leaprc.water.tip3p
        mol = loadpdb {fixed_pdb}
        solvatebox mol TIP3PBOX {box_padding}
        addions mol Na+ 0
        addions mol Cl- 0
        saveamberparm mol {prmtop} {inpcrd}
        quit
    """)

    tleap_in_file = os.path.join(output_dir, "tleap.in")
    with open(tleap_in_file, "w") as f:
        f.write(tleap_input)

    result = subprocess.run(
        [tleap_bin, "-f", tleap_in_file],
        capture_output=True,
        text=True,
        cwd=output_dir,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"tleap failed (exit {result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    # Save tleap log
    log_path = os.path.join(output_dir, "tleap.log")
    with open(log_path, "w") as f:
        f.write(result.stdout)

    return prmtop, inpcrd


# ---------------------------------------------------------------------------
# Step 3: Convert to GROMACS
# ---------------------------------------------------------------------------

def convert_to_gromacs(prmtop: str, inpcrd: str, output_dir: str) -> tuple:
    """Convert AMBER prmtop/inpcrd to GROMACS top/gro using ParmEd.

    Returns (top_path, gro_path).
    """
    if parmed is None:
        raise RuntimeError(
            "parmed is required for AMBER->GROMACS conversion. "
            "Install with: conda install -c conda-forge parmed"
        )

    top_path = os.path.join(output_dir, "system.top")
    gro_path = os.path.join(output_dir, "system.gro")

    amber = parmed.load_file(prmtop, inpcrd)
    amber.save(top_path, overwrite=True)
    amber.save(gro_path, overwrite=True)

    return top_path, gro_path


# ---------------------------------------------------------------------------
# Step 4: MDP files
# ---------------------------------------------------------------------------

MDP_EM = textwrap.dedent("""\
    ; Energy minimization - steepest descent
    integrator          = steep
    emtol               = 1000.0      ; kJ/mol/nm
    emstep              = 0.01        ; nm
    nsteps              = 50000

    nstlist             = 10
    cutoff-scheme       = Verlet
    ns_type             = grid
    coulombtype         = PME
    rcoulomb            = 1.0         ; nm
    rvdw                = 1.0         ; nm
    pbc                 = xyz
""")

MDP_NVT = textwrap.dedent("""\
    ; NVT equilibration - 100 ps
    integrator          = md
    nsteps              = 50000       ; 100 ps at 2 fs
    dt                  = 0.002       ; 2 fs

    nstxout             = 5000
    nstvout             = 5000
    nstenergy           = 5000
    nstlog              = 5000

    continuation        = no
    constraint_algorithm = lincs
    constraints         = h-bonds
    lincs_iter          = 1
    lincs_order         = 4

    cutoff-scheme       = Verlet
    ns_type             = grid
    nstlist             = 10
    coulombtype         = PME
    rcoulomb            = 1.0
    rvdw                = 1.0
    pbc                 = xyz

    tcoupl              = V-rescale
    tc-grps             = Protein Non-Protein
    tau_t               = 0.1   0.1
    ref_t               = 300   300

    pcoupl              = no

    gen_vel             = yes
    gen_temp            = 300
    gen_seed            = -1
""")

MDP_NPT = textwrap.dedent("""\
    ; NPT equilibration - 1 ns
    integrator          = md
    nsteps              = 500000      ; 1 ns at 2 fs
    dt                  = 0.002       ; 2 fs

    nstxout             = 5000
    nstvout             = 5000
    nstenergy           = 5000
    nstlog              = 5000

    continuation        = yes
    constraint_algorithm = lincs
    constraints         = h-bonds
    lincs_iter          = 1
    lincs_order         = 4

    cutoff-scheme       = Verlet
    ns_type             = grid
    nstlist             = 10
    coulombtype         = PME
    rcoulomb            = 1.0
    rvdw                = 1.0
    pbc                 = xyz

    tcoupl              = V-rescale
    tc-grps             = Protein Non-Protein
    tau_t               = 0.1   0.1
    ref_t               = 300   300

    pcoupl              = Parrinello-Rahman
    pcoupltype          = isotropic
    tau_p               = 2.0
    ref_p               = 1.0
    compressibility     = 4.5e-5

    gen_vel             = no
""")

MDP_PROD = textwrap.dedent("""\
    ; Production MD - 10 ns
    integrator          = md
    nsteps              = 5000000     ; 10 ns at 2 fs
    dt                  = 0.002       ; 2 fs

    nstxout-compressed  = 5000
    nstvout             = 0
    nstenergy           = 5000
    nstlog              = 5000

    continuation        = yes
    constraint_algorithm = lincs
    constraints         = h-bonds
    lincs_iter          = 1
    lincs_order         = 4

    cutoff-scheme       = Verlet
    ns_type             = grid
    nstlist             = 10
    coulombtype         = PME
    rcoulomb            = 1.0
    rvdw                = 1.0
    pbc                 = xyz

    tcoupl              = V-rescale
    tc-grps             = Protein Non-Protein
    tau_t               = 0.1   0.1
    ref_t               = 300   300

    pcoupl              = Parrinello-Rahman
    pcoupltype          = isotropic
    tau_p               = 2.0
    ref_p               = 1.0
    compressibility     = 4.5e-5

    gen_vel             = no
""")


def write_mdp_files(output_dir: str) -> dict:
    """Write standard GROMACS MDP files. Returns dict of name->path."""
    mdps = {
        "em.mdp": MDP_EM,
        "nvt.mdp": MDP_NVT,
        "npt.mdp": MDP_NPT,
        "prod.mdp": MDP_PROD,
    }
    paths = {}
    for name, content in mdps.items():
        path = os.path.join(output_dir, name)
        with open(path, "w") as f:
            f.write(content)
        paths[name] = path
    return paths


# ---------------------------------------------------------------------------
# Step 5: run.sh
# ---------------------------------------------------------------------------

def write_run_script(output_dir: str, gmx_bin: str = GMX_BIN) -> str:
    """Write a run.sh script for sequential GROMACS execution."""
    run_sh = os.path.join(output_dir, "run.sh")
    gpu_flags = "-ntmpi 1 -ntomp 8 -gpu_id 0"

    script = textwrap.dedent(f"""\
        #!/bin/bash
        set -euo pipefail

        GMX="{gmx_bin}"
        GPU_FLAGS="{gpu_flags}"

        echo "=== Energy Minimization ==="
        $GMX grompp -f em.mdp -c system.gro -p system.top -o em.tpr -maxwarn 2
        $GMX mdrun -deffnm em $GPU_FLAGS

        echo "=== NVT Equilibration (100 ps) ==="
        $GMX grompp -f nvt.mdp -c em.gro -r em.gro -p system.top -o nvt.tpr -maxwarn 2
        $GMX mdrun -deffnm nvt $GPU_FLAGS

        echo "=== NPT Equilibration (1 ns) ==="
        $GMX grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p system.top -o npt.tpr -maxwarn 2
        $GMX mdrun -deffnm npt $GPU_FLAGS

        echo "=== Production MD (10 ns) ==="
        $GMX grompp -f prod.mdp -c npt.gro -t npt.cpt -p system.top -o prod.tpr -maxwarn 2
        $GMX mdrun -deffnm prod $GPU_FLAGS

        echo "=== Done ==="
    """)

    with open(run_sh, "w") as f:
        f.write(script)
    os.chmod(run_sh, 0o755)

    return run_sh


# ---------------------------------------------------------------------------
# Step 6: Manifest
# ---------------------------------------------------------------------------

def write_manifest(
    output_dir: str,
    input_pdb: str,
    box_padding: float,
    engine: str,
    files: dict,
) -> str:
    """Write manifest.json with all files, parameters, timestamps."""
    manifest = {
        "pipeline": "apo-protein MD setup",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "input_pdb": os.path.abspath(input_pdb),
            "output_dir": os.path.abspath(output_dir),
            "box_padding_angstrom": box_padding,
            "engine": engine,
            "forcefield": "ff14SB",
            "water_model": "TIP3P",
            "ph": 7.4,
        },
        "files": files,
    }

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    input_pdb: str,
    output_dir: str,
    box_padding: float = 12.0,
    engine: str = "gromacs",
) -> str:
    """Run the full apo-protein MD setup pipeline.

    Returns the path to manifest.json.
    """
    os.makedirs(output_dir, exist_ok=True)

    files = {}

    # Step 1: Fix PDB
    print("[1/6] Fixing PDB structure and adding hydrogens at pH 7.4 ...")
    fixed_pdb = os.path.join(output_dir, "fixed.pdb")
    fix_pdb(input_pdb, fixed_pdb)
    files["fixed_pdb"] = os.path.abspath(fixed_pdb)

    # Step 2: tleap
    print(f"[2/6] Running tleap (ff14SB + TIP3P, padding={box_padding} A) ...")
    prmtop, inpcrd = run_tleap(fixed_pdb, output_dir, box_padding)
    files["prmtop"] = os.path.abspath(prmtop)
    files["inpcrd"] = os.path.abspath(inpcrd)

    # Step 3: Convert to GROMACS
    print("[3/6] Converting AMBER topology to GROMACS format ...")
    top_path, gro_path = convert_to_gromacs(prmtop, inpcrd, output_dir)
    files["gromacs_top"] = os.path.abspath(top_path)
    files["gromacs_gro"] = os.path.abspath(gro_path)

    # Step 4: MDP files
    print("[4/6] Writing GROMACS MDP files ...")
    mdp_paths = write_mdp_files(output_dir)
    for name, path in mdp_paths.items():
        files[name] = os.path.abspath(path)

    # Step 5: run.sh
    print("[5/6] Writing run.sh ...")
    run_sh = write_run_script(output_dir)
    files["run_sh"] = os.path.abspath(run_sh)

    # Step 6: Manifest
    print("[6/6] Writing manifest.json ...")
    manifest_path = write_manifest(
        output_dir, input_pdb, box_padding, engine, files
    )
    files["manifest"] = os.path.abspath(manifest_path)

    print(f"\nDone! Output directory: {os.path.abspath(output_dir)}")
    print(f"To run the simulation: cd {os.path.abspath(output_dir)} && bash run.sh")

    return manifest_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Automated apo-protein MD simulation setup pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Example:
                python setup_md.py input.pdb --output md_run/ --box-padding 12 --engine gromacs
        """),
    )
    parser.add_argument(
        "input_pdb",
        help="Input PDB file path",
    )
    parser.add_argument(
        "--output", "-o",
        default="md_run",
        help="Output directory (default: md_run)",
    )
    parser.add_argument(
        "--box-padding",
        type=float,
        default=12.0,
        help="Water box padding in Angstroms (default: 12.0)",
    )
    parser.add_argument(
        "--engine",
        choices=["gromacs"],
        default="gromacs",
        help="MD engine (default: gromacs)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not os.path.isfile(args.input_pdb):
        print(f"Error: Input PDB file not found: {args.input_pdb}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(
        input_pdb=args.input_pdb,
        output_dir=args.output,
        box_padding=args.box_padding,
        engine=args.engine,
    )


if __name__ == "__main__":
    main()
