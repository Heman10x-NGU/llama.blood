"""The loader must refuse damaged Inkling 2 model files: check_ink_load.py BLOOD_CPP MODEL_DIR

Every case is a copy of the real header with one change, in a sparse file of the right size, so no weights are read and
no GPU is needed. MODEL_DIR/model-00001-of-00001.safetensors can be the real file or only its header. The last line is
PASS or FAIL.
"""
import copy
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

NAME = "model-00001-of-00001.safetensors"


def main():
    binary, model = os.path.abspath(sys.argv[1]), sys.argv[2]
    with open(os.path.join(model, NAME), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        good = json.loads(f.read(n))
    names = [k for k in good if k != "__metadata__"]
    size = max(good[k]["data_offsets"][1] for k in names)
    text = [k for k in names if not k.startswith("model.visual.")]
    bias = "model.llm.layers.3.mlp.gate.bias"
    assert bias in good and len(text) == 822, "not the expected model file"
    bad = 0

    def case(label, want, head=None, change=None, data=size, length=None, config=None):
        """`want` is a part of the error, or None when the file must load."""
        nonlocal bad
        if head is None:
            h = copy.deepcopy(good)
            if change:
                change(h)
            head = json.dumps(h, separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(os.path.join(model, "config.json"), d)
            if config:
                c = json.load(open(f"{d}/config.json"))
                config(c)
                json.dump(c, open(f"{d}/config.json", "w"))
            with open(f"{d}/{NAME}", "wb") as f:
                f.write(struct.pack("<Q", len(head) if length is None else length) + head)
                f.truncate(max(0, 8 + len(head) + data))
            r = subprocess.run([binary, "info", d, "--inkling"], capture_output=True, text=True, timeout=60)
        said = (r.stderr + r.stdout).strip()
        ok = (r.returncode == 0 and "in use 822 " in said) if want is None else (r.returncode == 1 and want in said)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label}: exit {r.returncode}, {said.splitlines()[-1][:150] if said else 'no output'}")

    def edit(name, **k):
        return lambda h: h[name].update(k)

    def rename(old, new):
        def f(h):
            h[new] = h.pop(old)
        return f

    raw = json.dumps(good, separators=(",", ":")).encode()
    a, b = good[bias]["data_offsets"]
    case("the real header", None)
    case("metadata is ignored", None, change=lambda h: h.update({"__metadata__": {"format": "pt"}}))
    case("missing tensor", "missing tensor " + bias, change=rename(bias, "model.visual.x"))
    case("unknown tensor", "unexpected tensor", change=rename(next(k for k in names if k not in text), "model.llm.extra"))
    case("unknown type", "unknown type F64", change=edit(bias, dtype="F64"))
    case("type of another size", "bad data offsets", change=edit(bias, dtype="BF16"))
    case("same bytes, other type", "want F32", change=edit(bias, dtype="U8", shape=[512]))
    case("same bytes, other shape", "unexpected shape", change=edit(bias, shape=[2, 64]))
    case("zero dimension", "bad shape", change=edit(bias, shape=[0, 128]))
    case("huge dimensions", "bad shape", change=edit(bias, shape=[10**9] * 9))
    case("negative dimension", "not valid JSON", change=edit(bias, shape=[-128]))
    case("offsets past the end", "bad data offsets", change=edit(bias, data_offsets=[size, size + b - a]))
    case("offsets in the wrong order", "bad data offsets", change=edit(bias, data_offsets=[b, a]))
    case("offsets that overlap", "gap or overlap", change=edit(bias, data_offsets=[a - 4, b - 4]))
    case("offsets above 64 bits", "not valid JSON", change=edit(bias, data_offsets=[0, 2**64]))
    case("one offset", "bad data offsets", change=edit(bias, data_offsets=[a]))
    case("a tensor listed twice", "", head=raw[:-1] + b"," + json.dumps(bias).encode() + b":" + json.dumps(good[bias]).encode() + b"}")
    case("one byte too short", "", data=size - 1)
    case("one byte too long", "the file has", data=size + 1)
    case("header cut off", "", head=raw[:-9])
    case("header is a list", "not valid JSON", head=b"[1,2]")
    case("header is not UTF-8", "not", head=b'{"\xff\xfe":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}')
    case("empty header", "missing tensor", head=b"{}", data=0)
    case("header length past the end", "bad header length", length=2**63)
    case("header length above the limit", "bad header length", length=2**25)
    case("empty file", "too short", head=b"", data=-8)
    case("another model width", "hidden_size", config=lambda c: c["text_config"].update(hidden_size=2048))
    case("another number of passes", "num_passes", config=lambda c: c["text_config"]["loop_config"].update(num_passes=2))
    case("other local layers", "local_layer_ids", config=lambda c: c["text_config"].update(local_layer_ids=list(range(20))))
    case("another model type", "model_type", config=lambda c: c["text_config"].update(model_type="llama"))
    print("check_ink_load:", "PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(0 if bad == 0 else 1)


main()
