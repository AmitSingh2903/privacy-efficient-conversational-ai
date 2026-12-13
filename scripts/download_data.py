import argparse

from src.data.seamless import PROFILES, Seamless


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["seamless"], default="seamless")
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--label", choices=["naturalistic", "improvised"], default="naturalistic")
    p.add_argument("--official", choices=["train", "dev", "test"], default="train")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    Seamless(args.label, args.official).download(args.profile, args.limit)


if __name__ == "__main__":
    main()
