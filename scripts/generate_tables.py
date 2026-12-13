import argparse
from scripts.reporting import select, tables, errors

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="pilot")
    name = p.parse_args().profile
    records = select(name)
    print(tables(name, records))
    errors(name, records)
