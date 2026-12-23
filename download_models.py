"""Prepare local Qwen3 and BGE ONNX files before starting FastAPI."""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from backend.app.embedding import BGE
from backend.app.llm import Qwen

DATA = Path(__file__).resolve().parent / "data"


def install(repo, target, loader, patterns):
    print(f"{repo} → {target}", flush=True)
    if target.exists() and any(target.iterdir()):
        source = target / ".model-source"
        if source.exists() and source.read_text(encoding="utf-8") != repo:
            raise ValueError("請為不同模型指定新的目錄")
        loader(target)
        print("現有模型載入成功，略過下載。")
        return
    # Keep partial downloads out of the live directory and reuse them on retry.
    stage = target.with_name(target.name + ".partial")
    stage.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo, local_dir=stage, allow_patterns=patterns)
    if loader is BGE:
        (stage / "onnx/model.onnx").replace(stage / "model.onnx")
    loader(stage)
    if target.exists():
        target.rmdir()  # Only an empty directory can be replaced.
    (stage / ".model-source").write_text(repo, encoding="utf-8")
    stage.rename(target)
    print("下載完成，已通過後端載入檢查。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="下載並驗證本機 ONNX 模型")
    parser.add_argument(
        "--size", type=str.upper, choices=["0.6B", "1.7B", "4B"], default="0.6B"
    )
    parser.add_argument("--only", choices=["qwen", "bge"], help="只處理指定模型")
    args = parser.parse_args(argv)
    folder = "qwen3" if args.size == "0.6B" else f"qwen3-{args.size}"
    llm = Path(os.getenv("LOCAL_RAG_LLM_DIR", DATA / folder))
    bge = Path(os.getenv("LOCAL_RAG_BGE_DIR", DATA / "bge"))
    jobs = {
        "qwen": (
            f"onnx-community/Qwen3-{args.size}-ONNX",
            llm,
            Qwen,
            ["config.json", "tokenizer.json", "onnx/model_q4.onnx*"],
        ),
        "bge": (
            "Xenova/bge-small-zh-v1.5",
            bge,
            BGE,
            ["tokenizer.json", "onnx/model.onnx"],
        ),
    }
    failed = False
    for name, job in jobs.items():
        if args.only and name != args.only:
            continue
        try:
            install(*job)
        except Exception as exc:  # noqa: BLE001 - report each independent download
            reason = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {reason}" if reason else type(exc).__name__
            print(
                f"{name} 下載或載入失敗 ({detail})。請檢查 Hugging Face 連線、磁碟空間及 {job[1]}。",
                file=sys.stderr,
            )
            failed = True
        else:
            if name == "qwen" and folder != "qwen3":
                print(f'啟動後端前在 PowerShell 設定 $env:LOCAL_RAG_LLM_DIR = "{llm}"')
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
