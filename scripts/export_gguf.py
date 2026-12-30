"""Export a trained tw-pun-llm LoRA adapter to GGUF and generate an Ollama Modelfile."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.schema import SYSTEM_PROMPT

MODELFILE_TEMPLATE = '''FROM ./{gguf_filename}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER stop "<|im_end|>"

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
"""

SYSTEM """{system_prompt}"""
'''


def write_modelfile(out_dir: Path, gguf_filename: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = out_dir / "Modelfile"
    mf.write_text(
        MODELFILE_TEMPLATE.format(gguf_filename=gguf_filename, system_prompt=SYSTEM_PROMPT),
        encoding="utf-8",
    )
    return mf


def export_gguf(adapter_dir: str, out_dir: Path, quant: str = "q4_k_m", max_seq_length: int = 1024) -> None:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=quant)

    gguf_files = sorted(out_dir.glob("*.gguf"))
    gguf_name = gguf_files[0].name if gguf_files else f"tw-pun-llm-{quant}.gguf"
    mf = write_modelfile(out_dir, gguf_name)
    print(f"Exported GGUF to {out_dir} and wrote Ollama Modelfile: {mf}")
    print(f"Run with Ollama: cd {out_dir} && ollama create tw-pun-llm -f Modelfile && ollama run tw-pun-llm")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained LoRA adapter to GGUF + Ollama Modelfile.")
    parser.add_argument("--adapter", type=str, required=True, help="Path to trained LoRA adapter directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/gguf"))
    parser.add_argument("--quant", type=str, default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q8_0", "f16"])
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        print(f"Dry-run OK: adapter={args.adapter}, out_dir={args.out_dir}, quant={args.quant}")
        return
    export_gguf(args.adapter, args.out_dir, quant=args.quant, max_seq_length=args.max_seq_length)


if __name__ == "__main__":
    main()
