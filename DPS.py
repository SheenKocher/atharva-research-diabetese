"""Run with: streamlit run DPS.py"""
from pathlib import Path
import sys

# Also support launch from an unrelated working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diabetes_app import diabetes_predict, main

if __name__ == '__main__':
    main()
