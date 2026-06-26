from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

REPO_ID = "SALT-NLP/SWE-chat"
CONFIGS = ["sessions", "checkpoints", "commits", "repositories", "session_logs"]
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "swe-chat"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for config in CONFIGS:
        ds = load_dataset(REPO_ID, config, cache_dir=str(OUT_DIR / ".hf_cache"))
        config_dir = OUT_DIR / config
        config_dir.mkdir(exist_ok=True)
        for split, data in ds.items():
            out_path = config_dir / f"{split}.parquet"
            data.to_parquet(out_path)
            print(f"wrote {out_path} ({len(data)} rows)")


if __name__ == "__main__":
    main()
