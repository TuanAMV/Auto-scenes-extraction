"""Install the same pinned Qwen weights used by the browser model manager."""
import argparse
import os

from ..manga_studio.model_download import install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--restore-only", action="store_true")
    group.add_argument("--outpaint-only", action="store_true")
    group.add_argument("--speed-only", choices=("turbo8", "pruna6"))
    parser.add_argument("--proxy")
    parser.add_argument("--workers", type=int, help=argparse.SUPPRESS)  # old command lines
    args = parser.parse_args()
    if args.proxy:
        os.environ["HTTPS_PROXY"] = args.proxy
    keys = ["qwen", "control", "outpaint"]
    if args.restore_only:
        keys = ["restore"]
    elif args.outpaint_only:
        keys = ["outpaint"]
    elif args.speed_only:
        keys = [args.speed_only]
    for key in keys:
        install(key)
        print(f"{key}: SHA-256 OK", flush=True)


if __name__ == "__main__":
    main()
