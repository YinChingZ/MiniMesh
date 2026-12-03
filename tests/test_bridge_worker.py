"""Production worker admission and execution with the native module boundary mocked."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from minimesh.bench.workloads import prepare_workload, run_workload
from minimesh.core.memory_governor import NodeProfile
from minimesh.engine import mlxlm_native
from tests.test_pack1_foundation import _local_pool
from tests.test_pack5_6_bridge import _checkpoint, _FakeNative, _Reference


def test_worker_engine_selection_and_admitted_pp_execution(tmp_path, monkeypatch):
    # This fixture verifies the explicit non-MLX admission path with a NumPy mock.
    monkeypatch.setenv("MINIMESH_BACKEND", "numpy")
    reference = _Reference(*_checkpoint(tmp_path))
    config = dict(model_dir=tmp_path, model_engine="mlx_lm", prompt_length=5, decode_tokens=3,
                  microbatch_size=2, layer_ranges=((0, 2), (2, 4)), timeout=10.)
    profiles = [NodeProfile(16 * 2**30)] * 2
    calls = []
    monkeypatch.setattr(mlxlm_native, "require_native_runtime",
                        lambda backend, raw: calls.append(raw["model_type"]))
    monkeypatch.setattr(mlxlm_native, "NativeLayerRuntime", _FakeNative)
    case = "pp_adaptive"
    with _local_pool(2) as fleet, ThreadPoolExecutor(2) as pool:
        with pytest.raises(ValueError, match="requires the mlx tensor backend"):
            prepare_workload(fleet[0], config, case, profiles)
        jobs = []
        for net in fleet:
            # Keep NumPy arithmetic while exercising the worker's MLX selection,
            # including the same governor and loader used by the cluster launcher.
            monkeypatch.setattr(net.backend, "name", "mlx")
            planned = prepare_workload(net, config, case, profiles)
            assert planned.loader.payload_bytes_read == 0
            jobs.append(pool.submit(run_workload, net, config, case, prepared=planned))
        first, last = (job.result(15) for job in jobs)
    assert first["admission_signature"] == last["admission_signature"]
    assert first["model_engine"] == last["model_engine"] == "mlx_lm"
    assert len(calls) >= len(fleet)
    history = reference.empty()
    for token in first["prompt_token_ids"]:
        row, history = reference.step(token, history)
    expected = []
    for _ in range(config["decode_tokens"]):
        token = int(np.argmax(row))
        expected.append(token)
        row, history = reference.step(token, history)
    assert first["generated_token_ids"] == expected
