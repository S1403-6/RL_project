import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="no GUI window")
    return parser.parse_args()
