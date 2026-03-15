"""
Convenience entry point to run the Streamlit UI.

Usage: python main.py

Equivalent to: streamlit run ui/app.py (from project root).
"""

import subprocess
import sys
from pathlib import Path

def main():
    project_root = Path(__file__).resolve().parent
    app_path = project_root / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path), "--server.headless", "true"], cwd=project_root)

if __name__ == "__main__":
    main()
