"""Pre-stage Hugging Face models on the Prajna login node for offline GPU jobs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from lora_ft.phase0.probe import DEFAULT_MODELS


def stage_models(
    models: list[str],
    models_dir: Path,
    *,
    hf_token: str | None,
) -> list[dict[str, Any]]:
    """Download shortlisted base models into ``models_dir/<slug>``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    statuses: list[dict[str, Any]] = []

    for model_id in models:
        slug = model_id.replace("/", "--")
        dest = models_dir / slug
        if (dest / "config.json").exists():
            print(f"[cached] {model_id} -> {dest}")
            statuses.append({"model_id": model_id, "status": "cached", "path": str(dest)})
            continue

        print(f"[downloading] {model_id} -> {dest}")
        try:
            snapshot_download(
                repo_id=model_id,
                local_dir=str(dest),
                token=hf_token,
                ignore_patterns=["original/*", "*.msgpack", "*.h5", "*.ot"],
            )
            statuses.append({"model_id": model_id, "status": "downloaded", "path": str(dest)})
        except GatedRepoError as exc:
            print(
                f"[GATED/SKIPPED] {model_id}: accept the model licence on huggingface.co "
                f"and set HF_TOKEN in .env ({exc})"
            )
            statuses.append(
                {
                    "model_id": model_id,
                    "status": "gated_or_unauthorized",
                    "error": str(exc),
                }
            )
        except HfHubHTTPError as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code in (401, 403):
                print(
                    f"[GATED/SKIPPED] {model_id}: HTTP {code}. "
                    f"Accept licence on huggingface.co and set HF_TOKEN in .env."
                )
                statuses.append(
                    {"model_id": model_id, "status": "gated_or_unauthorized", "error": str(exc)}
                )
            else:
                print(f"[ERROR] {model_id}: {exc}")
                statuses.append({"model_id": model_id, "status": "error", "error": str(exc)})
        except Exception as exc:
            print(f"[ERROR] {model_id}: {type(exc).__name__}: {exc}")
            statuses.append(
                {"model_id": model_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            )

    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage shortlisted base models for offline GPU runs.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase0.yaml"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--status-out", type=Path, default=Path("runs/phase0/model_staging.json"))
    args = parser.parse_args(argv)

    load_dotenv()
    hf_token = os.environ.get("HF_TOKEN") or None

    cfg: dict[str, Any] = {}
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    models = list(args.models or cfg.get("models") or DEFAULT_MODELS)

    statuses = stage_models(models, args.models_dir, hf_token=hf_token)
    args.status_out.parent.mkdir(parents=True, exist_ok=True)
    args.status_out.write_text(json.dumps(statuses, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote model staging status to {args.status_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
