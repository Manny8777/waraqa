"""Export compact FP16-weight (24 MB) and per-tensor INT8 (14 MB) ONNX checkpoints from FP32 Waraqa models.

Benchmarks on x86 AVX2 CPU show:
- ``fp16w`` (24.3 MB, 2.0x smaller): 0.000% accuracy delta vs FP32 across 55 real book pages
  (3,450 printed harakat) and identical full-page CPU latency (ONNX Runtime constant-folds the
  FP16->FP32 casts once at session load). Recommended default checkpoint.
- ``int8`` (14.4 MB, 3.3x smaller, per-tensor QInt8): <=0.01% CER delta vs FP32 and 1.06-1.15x
  faster single-threaded inference (ideal for mobile/edge or bundled desktop apps).

Usage:
    python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1.onnx --mode fp16w --version v1
    python train/quantize.py --src runs/v1/waraqa-fp32.onnx --out runs/v1/v1-int8.onnx --mode int8 --version v1-int8
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def set_version_metadata(model: onnx.ModelProto, version: str | None) -> None:
    """Update or insert the ``version`` metadata property on an ONNX ModelProto."""
    if not version:
        return
    for prop in model.metadata_props:
        if prop.key == "version":
            prop.value = version
            return
    prop = model.metadata_props.add()
    prop.key = "version"
    prop.value = version


def export_fp16_weights(src: Path, out: Path, version: str | None = None, min_elems: int = 4096) -> Path:
    """Store large FP32 weight tensors as FP16 with load-time Cast back to FP32."""
    model = onnx.load(str(src))
    new_inits = []
    cast_nodes = []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems:
                f16_name = f"{init.name}_fp16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=f16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[f16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"cast_{init.name}",
                    )
                )
                continue
        new_inits.append(init)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    old_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes + old_nodes)
    set_version_metadata(model, version)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    return out


def export_int8_dynamic(src: Path, out: Path, version: str | None = None, signed: bool = True) -> Path:
    """Per-tensor dynamic INT8 quantization of MatMul/Gemm layers (keeps CNN Conv layers in FP32)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    orig = onnx.load(str(src))
    orig_meta = {p.key: p.value for p in orig.metadata_props}

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prep = Path(tmp) / "preproc.onnx"
        try:
            quant_pre_process(str(src), str(prep), skip_optimization=False, skip_symbolic_shape=False)
            quant_in = prep
        except Exception:
            quant_in = src

        quantize_dynamic(
            model_input=str(quant_in),
            model_output=str(out),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8 if signed else QuantType.QUInt8,
            per_channel=False,
        )

    qmodel = onnx.load(str(out))
    existing = {p.key for p in qmodel.metadata_props}
    for key, val in orig_meta.items():
        if key not in existing:
            prop = qmodel.metadata_props.add()
            prop.key, prop.value = key, val
    set_version_metadata(qmodel, version)
    onnx.save(qmodel, str(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export compact FP16-weight or INT8 ONNX checkpoints for Waraqa.")
    parser.add_argument("--src", type=Path, required=True, help="source FP32 .onnx checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="destination .onnx path")
    parser.add_argument("--mode", choices=["fp16w", "int8", "int8-u8"], default="fp16w")
    parser.add_argument("--version", help="override version tag embedded in ONNX metadata (e.g. v1, v1-int8)")
    args = parser.parse_args(argv)

    if args.mode == "fp16w":
        export_fp16_weights(args.src, args.out, version=args.version)
    else:
        export_int8_dynamic(args.src, args.out, version=args.version, signed=(args.mode == "int8"))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
