"""Tests for pfb_imaging.init_ray.

These mock ray.init because the behavior under test is which kwargs reach
ray.init: passing cluster properties (num_cpus, object_store_memory) while
connecting to an existing cluster raises inside Ray (see issue #254), and
exercising that for real would require an external cluster.
"""

import ray

from pfb_imaging import init_ray


def _patch_ray(monkeypatch, initialized=False):
    calls = []

    def fake_init(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(ray, "init", fake_init)
    monkeypatch.setattr(ray, "is_initialized", lambda: initialized)
    return calls


def test_local_address_forces_new_cluster_with_resources(monkeypatch):
    calls = _patch_ray(monkeypatch)
    runtime_env = {"env_vars": {"FOO": "1"}}

    init_ray(nworkers=4, ray_address="local", runtime_env=runtime_env, object_store_memory=1e9)

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["address"] == "local"
    assert kwargs["num_cpus"] == 4
    assert kwargs["object_store_memory"] == 1e9
    assert kwargs["runtime_env"] is runtime_env


def test_local_is_the_default_address(monkeypatch):
    calls = _patch_ray(monkeypatch)

    init_ray(nworkers=2)

    assert len(calls) == 1
    assert calls[0]["address"] == "local"
    assert calls[0]["num_cpus"] == 2


def test_existing_cluster_address_drops_cluster_properties(monkeypatch):
    calls = _patch_ray(monkeypatch)
    runtime_env = {"env_vars": {"FOO": "1"}}

    init_ray(nworkers=4, ray_address="10.0.0.1:6379", runtime_env=runtime_env, object_store_memory=1e9)

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["address"] == "10.0.0.1:6379"
    assert "num_cpus" not in kwargs
    assert "object_store_memory" not in kwargs
    assert kwargs["runtime_env"] is runtime_env


def test_no_reinit_when_already_initialized(monkeypatch):
    calls = _patch_ray(monkeypatch, initialized=True)

    init_ray(nworkers=4)

    assert calls == []


def test_local_cluster_gets_the_memory_budget_and_reaps_idle_workers(monkeypatch):
    # the imager's memory budget is the local cluster's Ray memory resource, and
    # idle pass-1 workers must not sit out pass 2 holding memory (#399)
    calls = _patch_ray(monkeypatch)

    init_ray(nworkers=4, memory=8 * 2**30, reap_idle_workers=True)

    kwargs = calls[0]
    assert kwargs["_memory"] == 8 * 2**30
    assert kwargs["_system_config"] == {"num_workers_soft_limit": 0}


def test_local_cluster_defaults_leave_memory_and_reaping_to_ray(monkeypatch):
    calls = _patch_ray(monkeypatch)

    init_ray(nworkers=4)

    assert "_memory" not in calls[0]
    assert "_system_config" not in calls[0]


def test_existing_cluster_address_drops_memory_and_reaping(monkeypatch):
    calls = _patch_ray(monkeypatch)

    init_ray(nworkers=4, ray_address="10.0.0.1:6379", memory=8 * 2**30, reap_idle_workers=True)

    assert "_memory" not in calls[0]
    assert "_system_config" not in calls[0]
