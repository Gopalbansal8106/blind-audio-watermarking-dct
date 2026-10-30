"""
pytest configuration — adds src/ to sys.path so tests can import the package.
"""
import sys
import os

# Add src/ directory to Python path for all tests
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
