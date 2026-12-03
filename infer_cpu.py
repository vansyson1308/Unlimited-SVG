"""Run Unlimited-SVG on a machine without an NVIDIA GPU (CPU only).

The model's remote code hard-codes ``.cuda()`` and ``torch.autocast("cuda")``.
This script redirects both to the CPU, keeps BF16 weights (fast on CPUs with
AVX512-BF16 / AMX), and streams generated tokens to ``<out>.partial.txt`` so a
long generation can be watched while it runs.

Usage:
    python infer_cpu.py IMAGE [--out output] [--temperature 0.6] [--max-new-tokens 30000]
                              [--model baidu/Unlimited-SVG] [--threads N] [--seed 0]

Expect it to be much slower than a GPU: a few tokens per second, so a detailed
photo (10k+ tokens) takes on the order of an hour.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer, TextStreamer

# --- Redirect CUDA-only calls in the remote model code to the CPU -------------
torch.Tensor.cuda = lambda self, *args, **kwargs: self
torch.nn.Module.cuda = lambda self, *args, **kwargs: self
_autocast = torch.autocast


class _CpuAutocast(_autocast):
    def __init__(self, device_type, *args, **kwargs):
        super().__init__("cpu" if device_type == "cuda" else device_type, *args, **kwargs)


torch.autocast = _CpuAutocast


# The released safetensors shard has no header metadata, which transformers
# 4.46 rejects. Report {"format": "pt"} instead of loading the whole state dict
# into RAM a second time (as the GPU example does), so it fits in ~16 GB.
import transformers.modeling_utils as _modeling_utils  # noqa: E402

_safe_open = _modeling_utils.safe_open


class _SafeOpen:
    def __init__(self, *args, **kwargs):
        self._inner = _safe_open(*args, **kwargs)

    def __enter__(self):
        self._handle = self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)

    def metadata(self):
        return self._handle.metadata() or {"format": "pt"}

    def __getattr__(self, name):
        return getattr(self._handle, name)


_modeling_utils.safe_open = _SafeOpen
# -----------------------------------------------------------------------------


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


class FileStreamer(TextStreamer):
    """Append decoded text to a file and report throughput on stderr."""

    def __init__(self, tokenizer, path):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=False)
        self.file = open(path, "w", encoding="utf-8")
        self.count = 0
        self.start = None

    def put(self, value):
        if self.start is None:  # the first call carries the prompt
            self.start = time.time()
        else:
            self.count += value.numel()
            if self.count % 200 == 0:
                rate = self.count / (time.time() - self.start)
                print(f"[{self.count} tokens, {rate:.1f} tok/s]", file=sys.stderr, flush=True)
        super().put(value)

    def on_finalized_text(self, text, stream_end=False):
        self.file.write(text)
        self.file.flush()
        if stream_end:
            self.file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--out", default="output")
    parser.add_argument("--model", default="baidu/Unlimited-SVG")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True,
    ).eval()

    streamer = FileStreamer(tokenizer, f"{args.out}.partial.txt")
    original_generate = model.generate

    def generate(*a, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(max_new_tokens=args.max_new_tokens, no_repeat_ngram_size=0,
                      repetition_penalty=1, streamer=streamer)
        if args.temperature > 0:
            kwargs.update(do_sample=True, temperature=args.temperature)
        else:
            kwargs.update(do_sample=False)
        return original_generate(*a, **kwargs)

    model.generate = generate

    start = time.time()
    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "input.png"
        with Image.open(args.image) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                method=Image.Resampling.BICUBIC, color=(127, 127, 127),
            ).save(prepared)
        with torch.inference_mode():
            raw = model.infer(
                tokenizer, prompt="<image> SVG:", image_file=str(prepared),
                output_path=directory, base_size=2048, image_size=2048,
                crop_mode=False, eval_mode=True,
            )
    print(f"Done in {time.time() - start:.0f}s", file=sys.stderr)

    Path(f"{args.out}.txt").write_text(raw, encoding="utf-8")
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        raise RuntimeError(f"Incomplete SVG. See {args.out}.txt.")
    svg = match.group()
    ElementTree.fromstring(svg)
    Path(f"{args.out}.svg").write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out}.svg", file=sys.stderr)


if __name__ == "__main__":
    main()
