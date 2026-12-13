import argparse
from src.data.validation import manifest, stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="smoke")
    m = manifest(parser.parse_args().profile)
    if stats(m["records"]) != m["stats"]:
        raise ValueError("Counts disagree")
    print(m["stats"], m["audit"])
