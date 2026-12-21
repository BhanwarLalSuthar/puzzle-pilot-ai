"""Build and validate the two local, dynamic ONNX actors for the MV3 diagnostic."""

import platform
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from puzzle_pilot.data.integrity import sha256_file  # noqa: E402
from puzzle_pilot.evaluation.held_out_run import model_fingerprint  # noqa: E402
from puzzle_pilot.search.policy import EXPORTS, Policy  # noqa: E402
from puzzle_pilot.training.run_files import write_json  # noqa: E402

OUT = ROOT / "experiments/phase10c"
MODELS = ROOT / "extension/public/models"
SIZES = range(4, 9)
OPSET = 18
LOGIT_LIMIT = 1e-4
PROB_LIMIT = 1e-5


def identity(name: str) -> tuple[torch.nn.Module, dict]:
    """Pin the checksummed portable package and recompute the tensor identity."""
    folder, digest = EXPORTS[name]
    model = Policy.load(name, root=ROOT / "artifacts").model
    count = sum(p.numel() for p in model.parameters())
    if (
        count != 301889
        or model.training
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise ValueError("Expected the frozen FP32 actor")
    return model, dict(
        name=name,
        parameters=count,
        manifest_sha256=digest,
        file_sha256=sha256_file(ROOT / "artifacts" / folder / "model.pt"),
        tensor_sha256=model_fingerprint(model),
    )


def cpu_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def export_actor(name: str, directory: Path) -> dict:
    """Keep the original forward, including GroupNorm and row-major flattening."""
    model, source = identity(name)
    n = torch.export.Dim("N", min=4, max=8)
    program = torch.onnx.export(
        model,
        (torch.zeros(2, 10, 6, 6),),
        dynamo=True,
        opset_version=OPSET,
        input_names=["features"],
        output_names=["logits"],
        optimize=False,
        dynamic_shapes=({0: torch.export.Dim("B", min=1), 2: n, 3: n},),
        external_data=False,
        verbose=False,
    )
    graph = program.model_proto
    # Exporter debug metadata includes local source paths and stack traces.
    graph.graph.ClearField("metadata_props")
    for item in [
        *graph.graph.node,
        *graph.graph.input,
        *graph.graph.output,
        *graph.graph.value_info,
    ]:
        item.ClearField("metadata_props")
    onnx.helper.set_model_props(
        graph, {"actor": name, "schema": "1", "tensor_sha256": source["tensor_sha256"]}
    )
    onnx.checker.check_model(graph, full_check=True)
    if {op.domain: op.version for op in graph.opset_import}.get("") != OPSET:
        raise ValueError("Unexpected ONNX opset")
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in graph.graph.initializer}
    for key, tensor in model.state_dict().items():
        np.testing.assert_array_equal(weights[key], tensor.numpy(), strict=True)
    path = directory / f"{name}.onnx"
    path.write_bytes(graph.SerializeToString(deterministic=True))
    session = cpu_session(path)
    for size in SIZES:
        for batch in (1, 2):
            data = (
                torch.arange(batch * 10 * size * size)
                .reshape(batch, 10, size, size)
                .remainder(3)
                .float()
            )
            logits = session.run(["logits"], {"features": data.numpy()})[0]
            if logits.shape != (batch, size**2) or logits.dtype != np.float32:
                raise ValueError("Invalid ONNX output")
            np.testing.assert_allclose(logits, model(data).numpy(), atol=LOGIT_LIMIT, rtol=0)
    after = identity(name)[1]
    if after != source or model_fingerprint(model) != source["tensor_sha256"]:
        raise ValueError("Actor changed during export")
    return dict(
        source=source,
        after=after,
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        input=session.get_inputs()[0].shape,
        output=session.get_outputs()[0].shape,
        dtype="float32",
        operators=dict(sorted(Counter(node.op_type for node in graph.graph.node).items())),
        opset=OPSET,
        checked_batches=[1, 2],
        checked_sizes=list(SIZES),
    )


def main() -> None:
    torch.set_num_threads(1)
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    versions = {
        k: version(k) for k in ("numpy", "torch", "onnx", "onnxscript", "onnx-ir", "onnxruntime")
    }
    models = {}
    for name in EXPORTS:
        models[name] = export_actor(name, MODELS)
        print(name, models[name]["bytes"], models[name]["sha256"], flush=True)
    write_json(
        OUT / "export_manifest.json",
        dict(
            command="python scripts/export_browser_models.py",
            python=platform.python_version(),
            versions=versions,
            models=models,
        ),
    )
    write_json(
        MODELS / "metadata.json",
        {
            name: {k: row[k] for k in ("sha256", "bytes", "input", "output", "opset", "dtype")}
            for name, row in models.items()
        },
    )


if __name__ == "__main__":
    main()
