#!/usr/bin/env python3
"""Turn a Looped-Qwen3.8-27B adapter into a plain single-pass PEFT LoRA that `xenithium-server --lora DIR` serves.

The Looped-Qwen adapter (https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B, `gated_workspace`, e.g.
v3.1/ckpt_200.safetensors + its .json) runs the core layers 24..39 twice and adds a workspace entry and cross-pass
mixers between the passes. In the released checkpoint the entry gate that would carry pass 0's state into pass 1 is
almost closed (tanh(g_state) about 0.001), so pass 1 starts from what pass 0 started from and the adapter's effect is
its LoRA. This script keeps exactly that LoRA and drops the loop:

  core layer 24 + j  <- the adapter's core step j LoRA, as pass 1 of T = 2 runs it (its per-pass gate folded into B)
  coda layer 40 + k  <- the adapter's coda LoRA k (k < coda_lora_layers)

The modules are self_attn q / k / v / o, mlp up / down and the Gated DeltaNet's linear_attn in_proj_qkv / in_proj_a /
in_proj_b / out_proj. The scale lora_alpha / r is folded into B, so the written config has lora_alpha == r.

usage: looped_qwen_to_lora.py ADAPTER.safetensors OUT_DIR [--meta ADAPTER.json] [--base NAME]
needs: torch, safetensors
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PEFT = "base_model.model.model.language_model.layers."
PROJS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
         "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--meta", help="the adapter's .json (default: next to it)")
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B", help="base_model_name_or_path to write (the model you serve)")
    a = ap.parse_args()
    raw = load_file(a.adapter, device="cpu")
    meta_p = Path(a.meta) if a.meta else Path(a.adapter).with_suffix(".json")
    lc = json.loads(meta_p.read_text()).get("loop_config", {}) if meta_p.is_file() else {}
    cs, ce = int(lc.get("core_start", 24)), int(lc.get("core_end", 40))
    alpha, n_coda = float(lc.get("lora_alpha", 32.0)), int(lc.get("coda_lora_layers", 12))
    per_pass = bool(lc.get("per_pass_conditioning", True))

    out, ranks = {}, set()

    def put(layer, proj, prefix, pass_gate):
        ka, kb = prefix + ".lora_a", prefix + ".lora_b"
        if ka not in raw or kb not in raw:
            return
        A, B = raw[ka].float(), raw[kb].float()
        r = A.shape[0]
        ranks.add(r)
        g = torch.ones(r)
        if pass_gate and per_pass and prefix + ".pass_delta" in raw:  # pass 1 of T = 2: pass slot 0, remaining slot 0
            g = g + raw[prefix + ".pass_delta"].float()[0] + raw[prefix + ".rem_delta"].float()[0]
        out[f"{PEFT}{layer}.{proj}.lora_A.weight"] = A.contiguous()
        out[f"{PEFT}{layer}.{proj}.lora_B.weight"] = (B * (g * (alpha / r)).unsqueeze(0)).contiguous()

    for j in range(ce - cs):
        for proj in PROJS:
            put(cs + j, proj, f"core_steps.{j}.layer.{proj}", True)
    for k in range(n_coda):
        for proj in PROJS:
            put(ce + k, proj, f"coda.{k}.{proj}", False)
    if not out:
        raise SystemExit("no core_steps.* / coda.* LoRA tensors: not a Looped-Qwen gated_workspace adapter?")
    if len(ranks) != 1:
        raise SystemExit(f"non-uniform LoRA ranks {sorted(ranks)}")
    r = ranks.pop()
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    save_file(out, str(od / "adapter_model.safetensors"))
    targets = sorted({k[len(PEFT):].split(".", 1)[1].rsplit(".lora_", 1)[0].split(".")[-1] for k in out})
    cfg = {"peft_type": "LORA", "r": r, "lora_alpha": r, "target_modules": targets, "bias": "none",
           "base_model_name_or_path": a.base}
    (od / "adapter_config.json").write_text(json.dumps(cfg, indent=1) + "\n", newline="\n")
    layers = sorted({int(k[len(PEFT):].split(".", 1)[0]) for k in out})
    print(f"{len(out)} tensors, rank {r}, layers {layers[0]}..{layers[-1]} -> {od}")


if __name__ == "__main__":
    main()
