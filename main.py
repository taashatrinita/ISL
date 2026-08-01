import sys
import subprocess
import os

def main():
    print("=================================================")
    print("🖐️ ISL Hand Gesture Detection - Streamlit Launcher")
    print("=================================================")
    print("Starting Streamlit frontend application...")
    
    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    
    cmd = [sys.executable, "-m", "streamlit", "run", app_path]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
