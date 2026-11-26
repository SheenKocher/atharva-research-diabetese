"""Compatibility entry point for the shared project application."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diabetes_app import diabetes_predict, main

if __name__ == '__main__':
    main()
