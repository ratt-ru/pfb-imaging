"""Sharing the core and memory budgets between the imager's passes (#399)."""

import re

import pytest

from pfb_imaging.utils.memplan import (
    GIB,
    PassPlan,
    available_cpus,
    available_memory,
    pass1_task_bytes,
    pass2_image_bytes,
    plan_pass,
)


def test_pass1_runs_one_task_per_pair_of_cores():
    # com08: 96 logical cores, pass 1 at 2 threads per task (the measured optimum)
    plan = plan_pass(1152, ncpu=96, node_cpus=96, task_bytes=[3 * GIB] * 1152, mem_limit=600 * GIB, nthreads=2)
    assert plan == PassPlan(nconcurrent=48, nthreads=2, task_cpus=2)


def test_pass2_shares_the_cores_between_the_images():
    # 15 images: all run at once with 96 // 15 threads each
    plan = plan_pass(15, ncpu=96, node_cpus=96, task_bytes=[25 * GIB] * 15, mem_limit=600 * GIB)
    assert plan == PassPlan(nconcurrent=15, nthreads=6, task_cpus=6)


def test_pass2_runs_time_resolved_images_together():
    # --no-concat-row with one band: 60 time images are not serialised at nband = 1
    plan = plan_pass(60, ncpu=96, node_cpus=96, task_bytes=[GIB] * 60, mem_limit=600 * GIB)
    assert plan == PassPlan(nconcurrent=60, nthreads=1, task_cpus=1)
    # never more images at once than there are cores to give them
    plan = plan_pass(200, ncpu=96, node_cpus=96, task_bytes=[GIB] * 200, mem_limit=600 * GIB)
    assert (plan.nconcurrent, plan.nthreads) == (96, 1)


def test_memory_caps_concurrency_and_the_threads_go_up():
    # 15 images of 30 GiB in 200 GiB: 6 fit, and they share all the cores
    plan = plan_pass(15, ncpu=96, node_cpus=96, task_bytes=[30 * GIB] * 15, mem_limit=200 * GIB)
    assert plan.nconcurrent == 6
    assert plan.nthreads == 16


def test_the_memory_cap_counts_the_largest_tasks():
    # three 40 GiB images and many small ones: 100 GiB fits two of the large ones
    sizes = [40 * GIB] * 3 + [GIB] * 12
    plan = plan_pass(15, ncpu=96, node_cpus=96, task_bytes=sizes, mem_limit=100 * GIB)
    assert plan.nconcurrent == 2


def test_a_task_never_claims_more_cpus_than_a_node_has():
    # a 2 x 48-core cluster: one image may not claim all 96, or Ray never schedules it
    plan = plan_pass(1, ncpu=96, node_cpus=48, task_bytes=[GIB], mem_limit=600 * GIB)
    assert plan.nthreads == 48
    plan = plan_pass(100, ncpu=96, node_cpus=1, task_bytes=[GIB] * 100, mem_limit=600 * GIB, nthreads=2)
    assert plan.nthreads == 1


def test_the_test_session_cluster_is_never_oversubscribed():
    # conftest.manage_ray starts num_cpus=2: a claim above 2 would hang the session
    p1 = plan_pass(8, ncpu=2, node_cpus=2, task_bytes=[GIB] * 8, mem_limit=8 * GIB, nthreads=2)
    p2 = plan_pass(4, ncpu=2, node_cpus=2, task_bytes=[GIB] * 4, mem_limit=8 * GIB)
    assert p1.task_cpus <= 2 and p2.task_cpus <= 2
    assert (p2.nconcurrent, p2.nthreads) == (2, 1)


def test_a_task_larger_than_the_budget_is_refused():
    with pytest.raises(ValueError, match="more than the memory budget"):
        plan_pass(4, ncpu=8, node_cpus=8, task_bytes=[GIB, 9 * GIB], mem_limit=8 * GIB)


def test_a_task_larger_than_any_node_is_refused():
    # 3 nodes of 100 GiB: a 120 GiB image fits the cluster's 300 GiB but no node,
    # and Ray would leave it pending forever
    with pytest.raises(ValueError, match="largest node"):
        plan_pass(4, ncpu=96, node_cpus=32, task_bytes=[120 * GIB], mem_limit=300 * GIB, node_memory=100 * GIB)


# Measured with memray on the ESO137 production command (com08, 8748^2, PSF x1.4,
# --baseline-groups, --transfer-model-from, 24 x 4): the largest pass-1 task and
# the largest pass-2 image. The estimates must cover them (D68).
COUNTS_CELLS = 14872 * 14872  # the padded image grid, 1.7 x 8748


def test_pass1_counts_every_output_correlation():
    # IQUV on the production counts grid under --double-accum: one dense float64
    # weight-sum accumulator per correlation, the int32 counts (compute_sparse_counts)
    # and the uint8 mask
    cells = COUNTS_CELLS
    est = pass1_task_bytes(loaded_bytes=0, counts_cells=cells, accum_itemsize=8, ncorr=4)
    assert est >= (4 * 8 + 4 + 1) * cells
    # and each further correlation's product (complex vis + real weight) at the precision
    nvis = 10**8
    i = pass1_task_bytes(GIB, cells, 8, ncorr=1, nvis=nvis, itemsize=8)
    iquv = pass1_task_bytes(GIB, cells, 8, ncorr=4, nvis=nvis, itemsize=8)
    assert iquv - i >= 3 * (16 + 8) * nvis + 3 * 8 * cells


def test_pass1_estimate_covers_the_measured_production_peak():
    est = pass1_task_bytes(loaded_bytes=546_157_080, counts_cells=COUNTS_CELLS, accum_itemsize=8)
    assert est >= 4_354_015_232


def test_pass2_estimate_covers_the_measured_production_peak():
    est = pass2_image_bytes(
        partition_bytes=[5_401_337_248],
        npix=76_527_504,
        npsf=150_062_500,
        ncorr=1,
        itemsize=4,
        counts_cells=COUNTS_CELLS,
        model_bytes=4_482_864_996,
    )
    measured = 26_315_812_864
    # covered, and not so loose that it would throttle pass 2 for nothing
    assert measured <= est <= 1.25 * measured


def test_pass2_estimate_follows_the_largest_partition():
    small = pass2_image_bytes([GIB, GIB], 4096**2, 0, 1, 4, 0)
    large = pass2_image_bytes([GIB, 8 * GIB], 4096**2, 0, 1, 4, 0)
    # concatenating the largest partition holds two copies of it
    assert large - small >= 2 * 7 * GIB


def test_ray_init_still_sizes_the_memory_resource():
    # init_ray passes the memory budget as ray.init's underscored _memory, which
    # is not in its signature but popped from its kwargs: a Ray upgrade that
    # drops it must fail here, not leave the budget silently unenforced. (A bare
    # "_memory" substring would also match object_store_memory.)
    import inspect

    import ray

    assert re.search(r"kwargs\.pop\(\s*[\"']_memory[\"']", inspect.getsource(ray.init))


def _cgroup_v2(tmp_path, files=None):
    """A fake unified hierarchy with the process in /job/step; files keyed by path, as 'job/cpu.max'."""
    root = tmp_path / "cg"
    (root / "job" / "step").mkdir(parents=True)
    for rel, text in (files or {}).items():
        (root / rel).write_text(text)
    proc = tmp_path / "cgroup"
    proc.write_text("0::/job/step\n")
    return str(root), str(proc)


def test_cpus_follow_the_affinity_and_any_cgroup_quota(tmp_path):
    import os

    nproc = len(os.sched_getaffinity(0))
    root, proc = _cgroup_v2(tmp_path)
    assert available_cpus(root, proc) == nproc
    # SLURM sets the quota on the job, an ancestor of the task's cgroup
    root, proc = _cgroup_v2(tmp_path / "q", {"job/cpu.max": "150000 100000", "job/step/cpu.max": "max 100000"})
    assert available_cpus(root, proc) == min(nproc, 2)


def test_memory_follows_any_cgroup_limit(tmp_path):
    import psutil

    host = psutil.virtual_memory().available
    root, proc = _cgroup_v2(tmp_path)
    # with no cgroup limit this is the host's own figure, sampled again a moment
    # later; on a busy runner it moves between the samples (by 200 KB on #426)
    assert available_memory(root, proc) <= host + 256 * 2**20
    # a 2 GiB job with 1.5 GiB charged, 0.5 GiB of it reclaimable page cache
    root, proc = _cgroup_v2(
        tmp_path / "m",
        {
            "job/memory.max": str(2 * GIB),
            "job/memory.current": str(3 * GIB // 2),
            "job/memory.stat": f"anon {GIB}\ninactive_file {GIB // 2}\n",
        },
    )
    assert available_memory(root, proc) == min(host, GIB)


def test_cgroup_v1_limits_are_honoured(tmp_path):
    root = tmp_path / "cg"
    for sub in ("memory/job", "cpu/job"):
        (root / sub).mkdir(parents=True)
    (root / "memory/job/memory.limit_in_bytes").write_text(str(GIB))
    (root / "memory/job/memory.usage_in_bytes").write_text("0")
    (root / "cpu/job/cpu.cfs_quota_us").write_text("100000")
    (root / "cpu/job/cpu.cfs_period_us").write_text("100000")
    proc = tmp_path / "cgroup"
    proc.write_text("4:memory:/job\n3:cpu,cpuacct:/job\n")
    assert available_memory(str(root), str(proc)) <= GIB
    assert available_cpus(str(root), str(proc)) == 1


def test_free_resources_are_read_again_until_the_view_settles(monkeypatch):
    """A stale Ray view (the last run's claims still counted) is re-read, not believed (#426)."""
    import ray

    from pfb_imaging.core.imager import settled_free_resources

    readings = iter([{"CPU": 0.95, "memory": GIB}, {"CPU": 0.95, "memory": GIB}, {"CPU": 2.0, "memory": GIB}])
    monkeypatch.setattr(ray, "available_resources", lambda: next(readings))
    assert settled_free_resources(timeout=5.0, poll=0.0)["CPU"] == 2.0


def test_a_short_cluster_is_still_reported_after_the_timeout(monkeypatch):
    import ray

    from pfb_imaging.core.imager import settled_free_resources

    monkeypatch.setattr(ray, "available_resources", lambda: {"CPU": 0.5, "memory": GIB})
    assert settled_free_resources(timeout=0.2, poll=0.05)["CPU"] == 0.5


def test_pass2_holds_one_counts_plane_whatever_the_correlations():
    # IQUV: the counts are one plane shared by every correlation (#432), the
    # weight sums one per correlation
    geom = dict(partition_bytes=[GIB], npix=1024**2, npsf=0, ncorr=4, itemsize=8, counts_cells=COUNTS_CELLS)
    counts = pass2_image_bytes(**geom, counts_planes=1)
    weights = pass2_image_bytes(**geom)
    assert weights - counts >= 3 * 8 * COUNTS_CELLS


def test_gain_solution_and_flag_workspaces_enter_the_pass1_estimate():
    from pfb_imaging.utils.memplan import MARGIN, pass1_task_bytes

    base = pass1_task_bytes(5000, 1000, 8, 4, 500)
    gained = pass1_task_bytes(5000, 1000, 8, 4, 500, gain_cells=132)
    assert abs((gained - base) - MARGIN * (132 * 4 * 4 * 16 + 3 * 500)) < 1
