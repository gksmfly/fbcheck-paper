# eval/label/unfair_voters.py
"""UNFAIR-ToS 다수결 투표자 forward 실행 (사전 등록: eval/prereg_unfair_majority.md, API 0)

대상(Qwen2.5-14B)과 같은 프롬프트(FWD_SYSTEM·FWD_FEWSHOT)·입력 형식·생성 길이·파서로 투표자 6종의 forward만 돌린다.

    # 형식 점검(결과 비보고, 모집단 밖 24문장): 사전 점검 전용
    CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 .venv/bin/python -m core.experiments.label.unfair_voters --smoke --gpu 1
    # 본 실행(승인·해시 기록 후, 이어서 가능)
    CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 .venv/bin/python -m core.experiments.label.unfair_voters --run --gpu 1
"""

import argparse
import gc
import json
import os
import time

from util.util import PROJECT_ROOT, load_jsonl, load_logger
from core.experiments.label.fbcheck_unfair_tos import FWD_FEWSHOT, FWD_SYSTEM, MAX_CHARS, RAW, _cats, population

logger = load_logger("unfair_voters.log")

VOTERS = ["gemma3-12b", "gemma3-4b", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen3-vl-4b", "qwen3-vl-8b"]
BATCH, MAX_NEW = 8, 220  # 대상 실행(fbcheck_unfair_tos.py)과 같음
OUT_DIR = PROJECT_ROOT / os.environ.get("UNFAIR_VOTER_DIR", "data/eval/label/e9_raw_unfair")


_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})


def _norm_quotes(text: str) -> str:
    """둥근 따옴표를 ASCII로 바꾼 뒤 JSON을 파싱한다(사전 등록 개정, 2026-12-07 — 형식 보정만, 라벨 내용은 안 건드림).

    gemma3-4b는 영어 프롬프트에서 “ ”로 JSON을 감싸 파싱이 깨진다(사전 점검 24문장 중 17건, 정규화 후 0건)."""
    return text.translate(_QUOTES)


def _gen(model, tok, dev, users: list[str]) -> list[dict | None]:
    """_gen_batch(fbcheck_unfair_tos)와 같은 방식. 차이는 gemma의 중복 BOS를 피하는 add_special_tokens 플래그뿐."""
    import torch

    from core.experiments.label.e9_local_labeling import _extract_json

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": FWD_SYSTEM}, *FWD_FEWSHOT, {"role": "user", "content": u}],
            tokenize=False,
            add_generation_prompt=True,
        )
        + "{"
        for u in users
    ]
    enc = tok(
        prompts, return_tensors="pt", padding=True, add_special_tokens=getattr(tok, "e9_add_special_tokens", True)
    ).to(dev)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
    return [
        _extract_json(_norm_quotes("{" + tok.decode(seq[enc["input_ids"].shape[1] :], skip_special_tokens=True)))
        for seq in out
    ]


def _rows(chunk: list[dict], outs: list[dict | None], t0: float) -> list[dict]:
    res = []
    for r, v in zip(chunk, outs):
        ok = v is not None
        span = v.get("evidence_span", "") if ok and isinstance(v.get("evidence_span"), str) else ""
        res.append(
            {
                "id": r["id"],
                "forward": _cats(v) if ok else [],
                "span": span,
                "parse_error": None if ok else "forward_failed",
                "elapsed_s": round((time.time() - t0) / len(chunk), 3),
            }
        )
    return res


def _run_model(key: str, rows: list[dict], gpu: int, out_path, resume: bool) -> dict:
    import torch

    from core.experiments.label.e9_local_labeling import load_model

    done = {r["id"] for r in load_jsonl(out_path)} if resume and out_path.exists() else set()
    todo = sorted([r for r in rows if r["id"] not in done], key=lambda r: len(r["text"]))
    logger.info(f"=== {key}: 전체 {len(rows)} · 남음 {len(todo)} ===")
    if not todo:
        return {"model": key, "n": 0}
    model, tok, _ = load_model(key, gpu)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = next(model.parameters()).device
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new = []
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), BATCH):
            chunk = todo[i : i + BATCH]
            t0 = time.time()
            for row in _rows(chunk, _gen(model, tok, dev, [f"Sentence:\n{r['text']}" for r in chunk]), t0):
                new.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (i // BATCH) % 25 == 0:
                logger.info(f"  [{key}] {i + len(chunk)}/{len(todo)}")
    err = sum(bool(r["parse_error"]) for r in new)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": key,
        "n": len(new),
        "parse_fail": err,
        "parse_fail_pct": round(err / max(1, len(new)) * 100, 1),
        "nonempty_pct": round(sum(bool(r["forward"]) for r in new) / max(1, len(new)) * 100, 1),
        "example": new[:2],
    }


def scored_rows() -> list[dict]:
    """본 실행 대상: 대상 forward가 파싱된 2,040문장(§49 채점 모집단)."""
    pop, _ = population()
    ok = {r["id"] for r in load_jsonl(RAW) if r["status"] != "ERROR"}
    rows = [r for r in pop if r["id"] in ok and 10 <= len(r["text"]) <= MAX_CHARS]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--models", default=",".join(VOTERS))
    a = ap.parse_args()
    keys = a.models.split(",")
    if a.smoke:
        _, smoke_rows = population()
        summary = [_run_model(k, smoke_rows, a.gpu, OUT_DIR / f"_smoke_{k}.jsonl", resume=False) for k in keys]
        for s in summary:
            print(json.dumps(s, ensure_ascii=False))
    elif a.run:
        rows = scored_rows()
        assert len(rows) == 2040, len(rows)
        for k in keys:
            print(json.dumps(_run_model(k, rows, a.gpu, OUT_DIR / f"{k}.jsonl", resume=True), ensure_ascii=False))
    else:
        ap.error("--smoke 또는 --run")


if __name__ == "__main__":
    main()
