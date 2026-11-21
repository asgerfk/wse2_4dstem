"""LSF job rendering."""
from __future__ import annotations

import pytest

from wse2_4dstem.hpc.lsf import JobSpec, render_job
from wse2_4dstem.sites import load_site


def test_cpu_template_renders_bsub_header():
    site = load_site("dtu_hpc")
    script = render_job(JobSpec(name="tilt_test", template="cpu_python",
                                command="python scripts/03a_tilt_series.py tilt/wse2_80kV.yaml",
                                n_cores=8, walltime="4:00"), site)

    assert "#BSUB -J tilt_test" in script
    assert f"#BSUB -q {site.lsf.queue_cpu}" in script
    assert "#BSUB -n 8" in script
    assert "#BSUB -W 4:00" in script
    assert "python scripts/03a_tilt_series.py" in script
    assert "export WSE2_4DSTEM_SITE=dtu_hpc" in script
    assert "module load python3/3.11.9" in script


def test_lammps_template_pins_threads_to_one():
    script = render_job(JobSpec(name="relax", template="cpu_mpi_lammps",
                                command="python scripts/02b_relax.py relax/default.yaml"),
                        load_site("dtu_hpc"))
    assert "export OMP_NUM_THREADS=1" in script


def test_lammps_job_drops_the_python_module_and_uses_its_own_venv():
    """The LAMMPS module loads its own python3; loading another one first aborts the load."""
    site = load_site("dtu_hpc")
    if not (site.lsf.lammps_module and site.lsf.venv_lammps):
        pytest.skip("this site does not separate the LAMMPS environment")

    script = render_job(JobSpec(name="relax", template="cpu_mpi_lammps", command="true"), site)
    assert f"module load {site.lsf.lammps_module}" in script
    assert "module load python3/" not in script
    assert site.lsf.venv_lammps in script

    # the abTEM template is unaffected: python module kept, normal venv
    other = render_job(JobSpec(name="tilt", template="cpu_python", command="true"), site)
    assert "module load python3/" in other
    assert site.lsf.venv in other
    assert site.lsf.lammps_module not in other


def test_job_can_override_the_venv():
    site = load_site("dtu_hpc")
    script = render_job(JobSpec(name="x", template="cpu_python", command="true",
                                venv="$HOME/other-env"), site)
    assert "source $HOME/other-env/bin/activate" in script


def test_render_without_lsf_settings_raises():
    with pytest.raises(ValueError, match="no LSF settings"):
        render_job(JobSpec(name="x", template="cpu_python", command="true"), load_site("laptop"))


def test_gpu_job_without_a_gpu_queue_raises():
    site = load_site("dtu_hpc")
    site.lsf.queue_gpu = None
    with pytest.raises(ValueError, match="queue_gpu"):
        render_job(JobSpec(name="x", template="gpu_abtem", command="true", n_gpus=1), site)


def test_gpu_job_loads_the_cuda_module_and_gpu_queue():
    site = load_site("dtu_hpc")
    script = render_job(JobSpec(name="x", template="gpu_abtem", command="true", n_gpus=1), site)
    assert f"#BSUB -q {site.lsf.queue_gpu}" in script
    assert f"module load {site.lsf.cuda_module}" in script


def test_gpu_site_is_dtu_hpc_with_device_gpu():
    cpu, gpu = load_site("dtu_hpc"), load_site("dtu_hpc_gpu")
    assert cpu.device == "cpu" and gpu.device == "gpu"
    assert cpu.lsf.gpu_site == "dtu_hpc_gpu" and gpu.lsf.gpu_site is None
    assert gpu.lsf.queue_gpu == cpu.lsf.queue_gpu and gpu.data_root == cpu.data_root


def test_gpus_switch_to_the_gpu_template_and_site():
    from wse2_4dstem.hpc.lsf import resolve_gpu_job

    template, n_gpus, site = resolve_gpu_job(None, 1, load_site("dtu_hpc"))
    assert (template, n_gpus, site.name, site.device) == ("gpu_abtem", 1, "dtu_hpc_gpu", "gpu")
    script = render_job(JobSpec(name="x", template=template, command="true", n_gpus=n_gpus), site)
    assert "export WSE2_4DSTEM_SITE=dtu_hpc_gpu" in script


def test_cpu_jobs_keep_the_cpu_site():
    from wse2_4dstem.hpc.lsf import resolve_gpu_job

    template, n_gpus, site = resolve_gpu_job(None, 0, load_site("dtu_hpc"))
    assert (template, n_gpus, site.name) == ("cpu_python", 0, "dtu_hpc")


@pytest.mark.parametrize("template, n_gpus", [("cpu_python", 1), ("cpu_mpi_lammps", 2), ("gpu_abtem", 0)])
def test_inconsistent_gpu_requests_raise(template, n_gpus):
    from wse2_4dstem.hpc.lsf import resolve_gpu_job

    with pytest.raises(ValueError):
        resolve_gpu_job(template, n_gpus, load_site("dtu_hpc"))
