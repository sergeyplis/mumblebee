#!/usr/bin/env python3
"""Export Kokoro-82M weights (with weight_norm folded), voice packs, and
deterministic PyTorch FP32 layer-by-layer reference fixtures into compact
64-byte-aligned `.khip` binary files for `kokoro-hip`.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from huggingface_hub import hf_hub_download

KHIP_MAGIC = b"KHIP"
KHIP_VERSION = 1
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_INT32 = 2


def write_khip(path: Path, tensors: Dict[str, np.ndarray]) -> None:
    """Write a dictionary of contiguous numpy arrays into a 64B-aligned .khip file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors.keys())
    header_size = 16
    entry_size = 128 + 4 + 4 + 16 + 8 + 8  # 168 bytes
    table_end = header_size + len(names) * entry_size
    cur_offset = (table_end + 63) & ~63

    entries = []
    blobs = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype == np.float32:
            dtype = DTYPE_FP32
        elif arr.dtype == np.float16:
            dtype = DTYPE_FP16
        elif arr.dtype == np.int32:
            dtype = DTYPE_INT32
        else:
            raise TypeError(f"Unsupported dtype {arr.dtype} for {name}")
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"Unsupported ndim {arr.ndim} for {name}")
        shape = list(arr.shape) + [1] * (4 - arr.ndim)
        raw = arr.tobytes()
        nbytes = len(raw)
        entries.append((name, dtype, arr.ndim, shape, cur_offset, nbytes))
        blobs.append((cur_offset, raw))
        cur_offset = (cur_offset + nbytes + 63) & ~63

    with path.open("wb") as f:
        f.write(struct.pack("<4sIII", KHIP_MAGIC, KHIP_VERSION, len(names), 0))
        for name, dtype, ndim, shape, offset, nbytes in entries:
            name_b = name.encode("utf-8")
            if len(name_b) >= 128:
                raise ValueError(f"Tensor name too long: {name}")
            name_b = name_b + b"\x00" * (128 - len(name_b))
            f.write(
                struct.pack(
                    "<128sII4IQQ",
                    name_b,
                    dtype,
                    ndim,
                    shape[0],
                    shape[1],
                    shape[2],
                    shape[3],
                    offset,
                    nbytes,
                )
            )
        for offset, raw in blobs:
            pos = f.tell()
            if offset > pos:
                f.write(b"\x00" * (offset - pos))
            f.write(raw)


def collect_folded_weights(model: torch.nn.Module) -> Dict[str, np.ndarray]:
    """Collect all KModel parameters in FP32 with weight_norm explicitly folded."""
    out: Dict[str, np.ndarray] = {}

    # 1. Fold weight_norm explicitly from weight_g and weight_v (never rely on cached mod.weight before forward!)
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "weight_g") and hasattr(mod, "weight_v"):
            dim = 0
            for hook in mod._forward_pre_hooks.values():
                if hasattr(hook, "dim"):
                    dim = hook.dim
            w = torch._weight_norm(mod.weight_v.detach(), mod.weight_g.detach(), dim).cpu().float().numpy()
            out[f"{mod_name}.weight"] = w

    # 2. Collect all remaining parameters, skipping unused pooler & trivial InstanceNorm1d weight/bias
    for name, param in model.state_dict().items():
        if name.endswith(".weight_g") or name.endswith(".weight_v"):
            continue
        if name.startswith("bert.pooler."):
            continue
        if ".norm.weight" in name or ".norm.bias" in name or ".norm1.norm." in name or ".norm2.norm." in name or ".adain1." in name and ".norm." in name or ".adain2." in name and ".norm." in name:
            # Verify trivial InstanceNorm1d params (weight == 1, bias == 0)
            arr = param.detach().cpu().float()
            if name.endswith(".weight"):
                assert float((arr - 1.0).abs().max()) == 0.0, f"Non-trivial {name}"
            else:
                assert float(arr.abs().max()) == 0.0, f"Non-trivial {name}"
            continue
        out[name] = param.detach().cpu().float().numpy()

    return out


@torch.no_grad()
def dump_verification_fixture(
    model: torch.nn.Module,
    voice_pack: torch.Tensor,
    phonemes: str,
    out_path: Path,
    seed: int = 12345,
) -> None:
    """Run KModel step-by-step in FP32 with fixed SineGen noise and dump all intermediates."""
    model.eval()
    vocab = model.vocab
    ids = [vocab[c] for c in phonemes if c in vocab]
    input_ids = torch.tensor([[0, *ids, 0]], dtype=torch.long)
    L = input_ids.shape[1]
    ref_s = voice_pack[len(phonemes) - 1].float().reshape(1, 256)
    s_pred = ref_s[:, 128:]
    s_dec = ref_s[:, :128]

    input_lengths = torch.tensor([L], dtype=torch.long)
    text_mask = torch.zeros((1, L), dtype=torch.bool)

    bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = model.bert_encoder(bert_dur).transpose(-1, -2)  # [1, 512, L]
    d = model.predictor.text_encoder(d_en, s_pred, input_lengths, text_mask)  # [1, L, 640]
    x_dur, _ = model.predictor.lstm(d)  # [1, L, 512]
    dur_logits = model.predictor.duration_proj(x_dur)  # [1, L, 50]
    dur_sum = torch.sigmoid(dur_logits).sum(dim=-1)  # [1, L]
    pred_dur = torch.round(dur_sum).clamp(min=1).long().squeeze(0)  # [L]

    indices = torch.repeat_interleave(torch.arange(L), pred_dur)
    T_frames = int(indices.shape[0])
    pred_aln_trg = torch.zeros((L, T_frames), dtype=torch.float32)
    pred_aln_trg[indices, torch.arange(T_frames)] = 1.0
    pred_aln_trg = pred_aln_trg.unsqueeze(0)

    en = d.transpose(-1, -2) @ pred_aln_trg  # [1, 640, T_frames]
    shared_out, _ = model.predictor.shared(en.transpose(-1, -2))  # [1, T_frames, 512]
    F0 = shared_out.transpose(-1, -2)
    for blk in model.predictor.F0:
        F0 = blk(F0, s_pred)
    F0_pred = model.predictor.F0_proj(F0).squeeze(1)  # [1, 2*T_frames]

    N = shared_out.transpose(-1, -2)
    for blk in model.predictor.N:
        N = blk(N, s_pred)
    N_pred = model.predictor.N_proj(N).squeeze(1)  # [1, 2*T_frames]

    t_en = model.text_encoder(input_ids, input_lengths, text_mask)  # [1, 512, L]
    asr = t_en @ pred_aln_trg  # [1, 512, T_frames]

    # Decoder body
    dec = model.decoder
    F0_c = dec.F0_conv(F0_pred.unsqueeze(1))
    N_c = dec.N_conv(N_pred.unsqueeze(1))
    x = torch.cat([asr, F0_c, N_c], dim=1)
    dec_encode = dec.encode(x, s_dec)
    asr_res = dec.asr_res(asr)
    x = dec_encode
    res = True
    for blk in dec.decode:
        if res:
            x = torch.cat([x, asr_res, F0_c, N_c], dim=1)
        x = blk(x, s_dec)
        if blk.upsample_type != "none":
            res = False
    dec_decode3 = x  # [1, 512, 2*T_frames]

    # Deterministic SineGen capture
    gen = dec.generator
    torch.manual_seed(seed)
    f0_up = gen.f0_upsamp(F0_pred[:, None]).transpose(1, 2)  # [1, L_high, 1]
    L_high = f0_up.shape[1]
    fn = f0_up * torch.arange(1, 10, dtype=torch.float32).view(1, 1, 9)
    rad_values = (fn / 24000.0) % 1.0
    rand_ini = torch.rand(1, 9)
    rand_ini[:, 0] = 0.0
    rad_values[:, 0, :] += rand_ini
    rad_low = torch.nn.functional.interpolate(
        rad_values.transpose(1, 2), scale_factor=1.0 / 300.0, mode="linear"
    ).transpose(1, 2)
    phase_low = torch.cumsum(rad_low, dim=1) * 2.0 * torch.pi
    phase_high = torch.nn.functional.interpolate(
        phase_low.transpose(1, 2) * 300.0, scale_factor=300.0, mode="linear"
    ).transpose(1, 2)
    sines = torch.sin(phase_high) * 0.1
    uv = (f0_up > 10.0).float()
    noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
    sine_noise = torch.randn_like(sines)
    sine_waves = sines * uv + noise_amp * sine_noise
    har_source = gen.m_source.l_tanh(gen.m_source.l_linear(sine_waves)).transpose(1, 2).squeeze(1)
    har_spec, har_phase = gen.stft.transform(har_source)
    har = torch.cat([har_spec, har_phase], dim=1)  # [1, 22, T_har]

    # Generator stages
    x = dec_decode3
    gen_stages = []
    for i in range(gen.num_upsamples):
        x = torch.nn.functional.leaky_relu(x, negative_slope=0.1)
        x_source = gen.noise_convs[i](har)
        x_source = gen.noise_res[i](x_source, s_dec)
        x = gen.ups[i](x)
        if i == gen.num_upsamples - 1:
            x = gen.reflection_pad(x)
        x = x + x_source
        xs = None
        for j in range(gen.num_kernels):
            rb = gen.resblocks[i * gen.num_kernels + j](x, s_dec)
            xs = rb if xs is None else xs + rb
        x = xs / gen.num_kernels
        gen_stages.append(x.clone())

    x = torch.nn.functional.leaky_relu(x)  # slope=0.01
    gen_post = gen.conv_post(x)  # [1, 22, T_har]
    spec = torch.exp(gen_post[:, :11, :])
    phase = torch.sin(gen_post[:, 11:, :])
    audio = gen.stft.inverse(spec, phase).squeeze()

    fixture = {
        "input_ids": input_ids.squeeze(0).to(torch.int32).numpy(),
        "ref_s": ref_s.squeeze(0).numpy(),
        "bert_dur": bert_dur.squeeze(0).numpy(),
        "d_en": d_en.squeeze(0).numpy(),
        "d": d.squeeze(0).numpy(),
        "dur_logits": dur_logits.squeeze(0).numpy(),
        "pred_dur": pred_dur.to(torch.int32).numpy(),
        "en": en.squeeze(0).numpy(),
        "shared_out": shared_out.squeeze(0).numpy(),
        "F0_pred": F0_pred.squeeze(0).numpy(),
        "N_pred": N_pred.squeeze(0).numpy(),
        "t_en": t_en.squeeze(0).numpy(),
        "asr": asr.squeeze(0).numpy(),
        "dec_encode": dec_encode.squeeze(0).numpy(),
        "dec_decode3": dec_decode3.squeeze(0).numpy(),
        "rand_ini": rand_ini.squeeze(0).numpy(),
        "sine_noise": sine_noise.squeeze(0).numpy(),
        "har_source": har_source.squeeze(0).numpy(),
        "har": har.squeeze(0).numpy(),
        "gen_stage0": gen_stages[0].squeeze(0).numpy(),
        "gen_stage1": gen_stages[1].squeeze(0).numpy(),
        "gen_post": gen_post.squeeze(0).numpy(),
        "audio": audio.numpy(),
    }
    write_khip(out_path, fixture)
    print(
        f"Wrote fixture {out_path}: L={L}, T_frames={T_frames}, "
        f"T_har={har.shape[-1]}, audio_samples={audio.numel()} ({audio.numel()/24000:.2f}s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="hexgrad/Kokoro-82M")
    ap.add_argument("--out", type=Path, required=True, help="Output .khip weights path")
    ap.add_argument("--voices-dir", type=Path, help="Directory to export raw float32 voice .bin files")
    ap.add_argument("--voices", nargs="*", default=["af_heart"], help="Voice names to export")
    ap.add_argument("--dump-fixture", type=Path, help="Optional verification fixture .khip path")
    ap.add_argument("--fixture-phonemes", default="həlˈoʊ fɹʌm kəkˈɔːɹoʊ ˌɔn stɹˈɪks hˈeɪloʊ")
    args = ap.parse_args()

    from kokoro import KModel, KPipeline

    model = KModel(repo_id=args.repo_id).eval()
    weights = collect_folded_weights(model)
    write_khip(args.out, weights)
    total_bytes = sum(a.nbytes for a in weights.values())
    print(f"Wrote {len(weights)} folded tensors ({total_bytes / (1024*1024):.2f} MiB) -> {args.out}")

    pipe = KPipeline(lang_code="a", model=False, repo_id=args.repo_id)
    if args.voices_dir:
        args.voices_dir.mkdir(parents=True, exist_ok=True)
        for vname in args.voices:
            v = pipe.load_voice(vname).detach().cpu().float().reshape(-1, 256).numpy()
            vpath = args.voices_dir / f"{vname}.bin"
            np.ascontiguousarray(v, dtype=np.float32).tofile(vpath)
            print(f"Wrote voice {vname} {list(v.shape)} -> {vpath}")

    if args.dump_fixture:
        v = pipe.load_voice(args.voices[0])
        dump_verification_fixture(model, v, args.fixture_phonemes, args.dump_fixture)


if __name__ == "__main__":
    main()
