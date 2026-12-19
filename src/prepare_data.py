"""Convert the raw ARFF file to the pickle used by the figure scripts."""
from __future__ import annotations
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw

def main():
    os.makedirs("data", exist_ok=True)
    df = load_raw("data/creditcard.arff")
    df.to_pickle("data/creditcard.pkl")
    print("saved data/creditcard.pkl with shape", df.shape)

if __name__ == "__main__":
    main()
