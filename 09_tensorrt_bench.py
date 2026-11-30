"""Optional - same-backend comparison of all five models in TensorRT (Sections IV-E, V).

PyTorch cannot run real INT8 GEMMs on the GPU, so INT8 latency needs TensorRT, and to
keep the comparison apples-to-apples EVERY model is built as a TensorRT engine:

  1. Export each model to ONNX in FP32. INT8 layers export their fake quantization as
     QuantizeLinear/DequantizeLinear (Q/DQ) pairs, which tell TensorRT exactly which
     tensors to run in INT8 and with which scales (explicit quantization).
  2. Build an engine with flags matching the model:
        fp32: none   fp16: FP16   uniform_fp16_24: FP16 + SPARSE_WEIGHTS
        uniform_int8: FP16 + INT8   adaptive: FP16 + INT8 (+ SPARSE_WEIGHTS)
  3. INSPECT the engine: TensorRT may run an eligible layer on a dense or higher-precision
     kernel if that is faster, so the chosen precision and tactic of every layer is read
     from the engine inspector, and the builder's "sparse" log messages are saved.
  4. Measure validation accuracy, latency (CUDA events, 50 + 200 iterations), throughput
     and energy with the engine.

Needs:  pip install tensorrt onnx   (TensorRT 10.8 or newer for Blackwell GPUs)
If TensorRT cannot be set up, report INT8 as accuracy + theoretical storage only (Section V).
"""
import copy
import json
import re
import time

import torch
import torch.nn as nn

from accel import config as C
from accel.assign import (MODEL_KINDS, get_assignment, has_int8, has_sparse, load_recovered,
                          make_variant, storage_mb)
from accel.bench import measure_energy, time_fn
from accel.data import benchmark_inputs, make_loader
from accel.model import load_model
from accel.pipeline import DataContext, get_act_amax
from accel.quant import QuantLinear
from accel.sparsity import strip_masks
from accel.utils import (base_parser, free_memory, print_table,
                         save_json, setup, software_info)

INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]
TARGET_RE = re.compile(r"layer\.(\d+)/(attention/self/query|attention/self/key|attention/self/value|"
                       r"attention/output/dense|intermediate/dense|output/dense)/")


class LogitsOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits


def export_onnx(model, tokenizer, data, path, half=False, device=torch.device("cpu")):
    """ONNX export with a dynamic batch dimension and 128-token sequences.

    TensorRT 11 (and strongly typed TensorRT 10 networks) run every layer in the precision
    the ONNX file declares; builder flags such as FP16/INT8 no longer exist. So every model
    except FP32 is exported in FP16. INT8 layers (QuantLinear) stay FP32 around their Q/DQ
    nodes so their weights and scales remain plain constants, which TensorRT fuses into
    INT8 kernels."""
    model = model.float().eval()
    strip_masks(model)
    if half:
        model.half()
        for m in model.modules():
            if isinstance(m, QuantLinear):
                m.float()
    model.to(device)
    ex = benchmark_inputs(tokenizer, data.validation, 2, device)
    args = tuple(ex[n] for n in INPUT_NAMES)
    kwargs = dict(input_names=INPUT_NAMES, output_names=["logits"],
                  dynamic_axes={n: {0: "batch"} for n in INPUT_NAMES + ["logits"]},
                  opset_version=17, do_constant_folding=True)
    with torch.no_grad():
        try:
            torch.onnx.export(LogitsOnly(model), args, str(path), dynamo=False, **kwargs)
        except TypeError:   # older PyTorch without the `dynamo` argument
            torch.onnx.export(LogitsOnly(model), args, str(path), **kwargs)
    import onnx
    # The exporter de-duplicates equal constants (e.g. Q, K and V share one input scale) and
    # inserts Identity nodes; rewire them so every Q/DQ scale is a plain initializer.
    m = onnx.load(str(path))
    graph = m.graph
    inits = {i.name for i in graph.initializer}
    alias = {n.output[0]: n.input[0] for n in graph.node if n.op_type == "Identity" and n.input[0] in inits}
    if alias:
        for n in graph.node:
            for k, name in enumerate(n.input):
                if name in alias:
                    n.input[k] = alias[name]
        keep = [n for n in graph.node if not (n.op_type == "Identity" and n.output[0] in alias)]
        del graph.node[:]
        graph.node.extend(keep)
        onnx.save(m, str(path))
    ops = [n.op_type for n in graph.node]
    return {"QuantizeLinear": ops.count("QuantizeLinear"), "DequantizeLinear": ops.count("DequantizeLinear"),
            "MatMul": ops.count("MatMul") + ops.count("Gemm")}


def classify_precision(text):
    t = text.lower()
    if "int8" in t:
        return "INT8"
    if "fp16" in t or "half" in t:
        return "FP16"
    if "fp32" in t or "float" in t:
        return "FP32"
    return "unknown"


def build_engine(onnx_path, flags, max_batch, max_len, strict_fp32=False):
    import tensorrt as trt

    class CaptureLogger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.lines = []

        def log(self, severity, msg):
            sev = int(severity)
            if sev <= 3 or "sparse" in msg.lower():       # keep INFO and above, plus any sparsity message
                self.lines.append(f"[{severity.name if hasattr(severity, 'name') else sev}] {msg}")
            if sev <= 1:
                print(f"  TensorRT: {msg}")

    logger = CaptureLogger()
    builder = trt.Builder(logger)
    try:
        network = builder.create_network(0)
    except TypeError:
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + "; ".join(errs))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    for f in flags:
        if hasattr(trt.BuilderFlag, f):
            cfg.set_flag(getattr(trt.BuilderFlag, f))
        else:
            print(f"  note: this TensorRT has no BuilderFlag.{f}")
    if strict_fp32 and hasattr(trt.BuilderFlag, "TF32"):
        cfg.clear_flag(trt.BuilderFlag.TF32)     # true FP32, matching the PyTorch protocol
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        profile.set_shape(network.get_input(i).name, (1, max_len), (32, max_len), (max_batch, max_len))
    cfg.add_optimization_profile(profile)
    t0 = time.time()
    serialized = builder.build_serialized_network(network, cfg)
    if serialized is None:
        raise RuntimeError("engine build failed (see the build log)")
    build_s = time.time() - t0
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    return engine, logger.lines, build_s, serialized.nbytes


def inspect_engine(engine, log_lines):
    """Precision and tactic of every engine layer, focusing on the 72 target MatMuls."""
    import tensorrt as trt
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info.get("Layers", [])
    summary = {"n_engine_layers": len(layers), "fused_foreign_nodes": 0, "targets": {}, "precision_counts": {},
               "sparse_tactic_layers": 0,
               "sparse_log_messages": [ln for ln in log_lines if "sparse" in ln.lower()]}
    for L in layers:
        if not isinstance(L, dict):
            continue
        name, tactic = str(L.get("Name", "")), str(L.get("TacticName", ""))
        if "ForeignNode" in name or "myelin" in str(L.get("LayerType", "")).lower():
            summary["fused_foreign_nodes"] += 1
        fmts = " ".join(str(io.get("Format/Datatype", "")) for io in L.get("Inputs", []) + L.get("Outputs", [])
                        if isinstance(io, dict))
        prec = classify_precision(fmts)
        sparse = "sparse" in tactic.lower()
        summary["sparse_tactic_layers"] += int(sparse)
        for blk, kind in TARGET_RE.findall(name):
            key = f"L{blk}.{kind}"
            summary["targets"].setdefault(key, []).append(
                {"engine_layer": name[:120], "type": L.get("LayerType"), "precision": prec,
                 "tactic": tactic[:120], "sparse_tactic": sparse})
            summary["precision_counts"][prec] = summary["precision_counts"].get(prec, 0) + 1
    if summary["fused_foreign_nodes"] and not summary["targets"]:
        summary["note"] = ("TensorRT fused the encoder into Myelin 'ForeignNode' layers, so per-MatMul "
                           "precision is not exposed by the inspector; see the raw JSON and build log.")
    return info, summary


class TrtRunner:
    """Runs an engine with PyTorch CUDA tensors as input/output buffers."""

    def __init__(self, engine):
        import tensorrt as trt
        self.trt, self.engine = trt, engine
        self.ctx = engine.create_execution_context()
        # TensorRT adds extra synchronization on the default stream, so use our own
        self.stream = torch.cuda.Stream()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
                       trt.int64: torch.int64, trt.int8: torch.int8, trt.bool: torch.bool}

    def bind(self, feed):
        keep = {}
        for n in self.inputs:
            t = feed[n].to(self.dtypes[self.engine.get_tensor_dtype(n)]).contiguous()
            keep[n] = t
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, t.data_ptr())
        self.out = {}
        for n in self.outputs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)),
                            dtype=self.dtypes[self.engine.get_tensor_dtype(n)], device="cuda")
            self.ctx.set_tensor_address(n, o.data_ptr())
            self.out[n] = o
        self._keep = keep
        return self.out

    def run(self):
        self.ctx.execute_async_v3(self.stream.cuda_stream)


def trt_accuracy(runner, tokenizer, data):
    loader = make_loader(tokenizer, data.validation, 32, pad_to_max=True)
    correct = n = 0
    for batch in loader:
        out = runner.bind({k: batch[k].cuda() for k in INPUT_NAMES})
        torch.cuda.synchronize()
        runner.run()
        torch.cuda.synchronize()
        pred = out["logits"].float().argmax(-1).cpu()
        correct += (pred == batch["labels"]).sum().item()
        n += len(pred)
    return correct / n


FLAGS = {"fp32": [], "fp16": ["FP16"]}


def main():
    p = base_parser(__doc__)
    p.add_argument("--models", nargs="+", default=MODEL_KINDS, choices=MODEL_KINDS)
    p.add_argument("--energy-seconds", type=float, default=5.0)
    p.add_argument("--keep-onnx", action="store_true")
    args = p.parse_args()
    device, rdir = setup(args)
    if device.type != "cuda":
        raise SystemExit("TensorRT needs a CUDA GPU.")
    import tensorrt as trt
    tdir = rdir / "tensorrt"
    tdir.mkdir(parents=True, exist_ok=True)

    tokenizer, base = load_model(args.model, attn="eager")
    data = DataContext(args, tokenizer, rdir)
    act_amax = None
    results = {"software": {**software_info(), "tensorrt": trt.__version__}, "models": {}}
    onnx_cache = {}

    for kind in args.models:
        print(f"\n=== {kind} ===")
        r = {}
        try:
            # ---- build the PyTorch model that gets exported
            if kind in ("fp32", "fp16"):
                model, assignment = copy.deepcopy(base), get_assignment(kind, base, rdir)
                r["recovered"] = None
            else:
                ckpt = rdir / "checkpoints" / f"{kind}.pt"
                if ckpt.exists():
                    _, model, assignment = load_recovered(ckpt, args.model, attn="eager")
                    r["recovered"] = True
                else:
                    assignment = get_assignment(kind, base, rdir)
                    if has_int8(assignment) and act_amax is None:
                        ref16 = copy.deepcopy(base).half().to(device)
                        act_amax = get_act_amax(ref16, data, device, rdir, args.model)
                        del ref16
                    model = make_variant(copy.deepcopy(base), assignment, act_amax)
                    r["recovered"] = False
            r["target_storage_mb"] = storage_mb(model, assignment)
            flags = FLAGS.get(kind) or (["FP16"] + (["INT8"] if has_int8(assignment) else [])
                                        + (["SPARSE_WEIGHTS"] if has_sparse(assignment) else []))
            r["builder_flags"] = flags

            # ---- export: FP32 for the fp32 model, FP16 (+ INT8 Q/DQ) for every other model
            path = tdir / f"{kind}.onnx"
            r["onnx_precision"] = "fp32" if kind == "fp32" else "fp16"
            print(f"  exporting {path.name} ({r['onnx_precision']}) ...")
            onnx_cache[kind] = (path, export_onnx(model, tokenizer, data, path,
                                                  half=(kind != "fp32"), device=device))
            onnx_path, r["onnx_ops"] = onnx_cache[kind]
            n_int8 = sum(o.startswith("int8") for o in assignment.values())
            if n_int8 and r["onnx_ops"]["QuantizeLinear"] < 2 * n_int8:
                print(f"  WARNING: expected >= {2 * n_int8} QuantizeLinear nodes, found {r['onnx_ops']['QuantizeLinear']}")
            del model
            free_memory()

            # ---- build, inspect
            print(f"  building engine with flags {flags} ...")
            engine, log_lines, r["build_seconds"], r["engine_mb"] = build_engine(
                onnx_path, flags, max(args.batch_sizes), C.MAX_LEN, strict_fp32=(kind == "fp32"))
            r["engine_mb"] /= 1e6
            (tdir / f"{kind}_build.log").write_text("\n".join(log_lines))
            info, r["inspection"] = inspect_engine(engine, log_lines)
            save_json(info, tdir / f"{kind}_layers.json")
            print(f"  engine {r['engine_mb']:.1f} MB; target-layer precisions {r['inspection']['precision_counts']}; "
                  f"sparse tactics {r['inspection']['sparse_tactic_layers']}")
            for m in r["inspection"]["sparse_log_messages"][:4]:
                print("   ", m[:200])

            # ---- accuracy, latency, energy
            runner = TrtRunner(engine)
            r["validation_accuracy"] = trt_accuracy(runner, tokenizer, data)
            r["latency"], r["energy"] = {}, {}
            for bs in args.batch_sizes:
                feed = benchmark_inputs(tokenizer, data.validation, bs, device)
                runner.bind(feed)
                torch.cuda.synchronize()
                with torch.cuda.stream(runner.stream):   # CUDA events are recorded on the engine's stream
                    t = time_fn(runner.run, device, args.warmup, args.iters)
                t["throughput_seq_per_s"] = bs / (t["median_ms"] / 1e3)
                r["latency"][bs] = t
                if args.energy_seconds > 0:
                    with torch.cuda.stream(runner.stream):
                        r["energy"][bs] = measure_energy(runner.run, device, bs, args.energy_seconds)
                print(f"  batch {bs:4d}: {t['median_ms']:.3f} ms ({t['throughput_seq_per_s']:.0f} seq/s)")
            print(f"  validation accuracy (TensorRT) {r['validation_accuracy']:.4f}")
            del runner, engine
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"
            print(f"  FAILED: {r['error']}")
        results["models"][kind] = r
        free_memory()

    if not args.keep_onnx:
        for path, _ in onnx_cache.values():
            for f in path.parent.glob(path.name + "*"):
                f.unlink()

    rows = []
    for kind, r in results["models"].items():
        row = {"model": kind, "val_acc": r.get("validation_accuracy"), "engine_MB": r.get("engine_mb"),
               "error": r.get("error")}
        for bs in args.batch_sizes:
            row[f"bs{bs}_ms"] = r.get("latency", {}).get(bs, {}).get("median_ms")
        rows.append(row)
    print()
    print_table(rows, ["model", "val_acc", "engine_MB"] + [f"bs{b}_ms" for b in args.batch_sizes] + ["error"])
    save_json(results, rdir / "tensorrt_bench.json")


if __name__ == "__main__":
    main()
