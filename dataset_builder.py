#!/usr/bin/env python3

import csv
import os

DATASET_FILE = "dataset.csv"

def ensure_header():
    """Create dataset.csv with header if it doesn't exist."""
    if not os.path.exists(DATASET_FILE):
        with open(DATASET_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["url", "label"])
        print("[*] Created dataset.csv with header.")


def append_row(url, label):
    """Append a new labeled sample to dataset.csv."""
    with open(DATASET_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([url, label])


def main():
    print("============================================")
    print("     Dataset Builder for Phishing URLs       ")
    print("============================================")
    print("Paste URLs below. Type 'exit' to quit.\n")
    print("Labels: 0 = legit, 1 = phishing\n")

    ensure_header()

    while True:
        url = input("Enter URL: ").strip()

        if url.lower() in ("exit", "quit"):
            print("\n[*] Exiting dataset builder.")
            break

        if not url:
            print("Empty input. Try again.\n")
            continue

        # Ask for label
        label = input("Mark this as legit (0) or phishing (1): ").strip()

        while label not in ("0", "1"):
            print("Invalid label. Use 0 for legit, 1 for phishing.")
            label = input("Mark this as 0 or 1: ").strip()

        append_row(url, label)
        print(f"[+] Added to dataset.csv → {url} , {label}\n")


if __name__ == "__main__":
    main()
