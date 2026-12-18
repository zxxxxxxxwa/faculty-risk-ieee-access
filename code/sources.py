"""List source URLs, print a curl config or verify a read-only external archive."""

import argparse
import hashlib
import json
from paths import RAW, SOURCES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "check", "curl"])
    parser.add_argument("group", choices=["study", "history", "notices"], default="study", nargs="?")
    args = parser.parse_args()
    for name, item in SOURCES.items():
        if item["group"] != args.group:
            continue
        path = RAW / name
        if not path.resolve().is_relative_to(RAW):
            raise ValueError(path)
        if args.action == "list":
            print(name, item["url"])
        elif args.action == "curl":
            print("url =", json.dumps(item["url"]))
            print("output =", json.dumps(name))
        else:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != item["sha256"]:
                raise ValueError(f"Archive differs from study version: {path}")
    if args.action == "check":
        print("Verified", args.group)


if __name__ == "__main__":
    main()
