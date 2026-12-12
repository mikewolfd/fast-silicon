import json
from pathlib import Path
from fast_shared import spill_guard as sg
from fast_shared import topk_metal as candidate

ctx = sg._CollectorCtx(Path.cwd(), "fast-shared", "topk_metal")
for stable in (False, True):
    ctx.capture_one(
        "hist11_stable" if stable else "hist11",
        candidate,
        lambda stable=stable: candidate._build_hist11_fp16bin_topk_f32_kernel(
            stable_ties=stable
        ),
        t_metal="float",
        buf_overrides={
            "scores": "const device float*",
            "complete": "const device int*",
            "cfg": "const device int*",
            "blocks": "device int*",
        },
    )
rows = [sg.audit_kernel_spec(s).to_dict() for s in ctx.specs]
print(rows)
Path("result.json").write_text(json.dumps(rows))
