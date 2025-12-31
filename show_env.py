import sys, os, torch

print("=== PYTHON ENV INFO (inside msprof application) ===")
print("sys.executable :", sys.executable)
print("sys.argv       :", sys.argv)
print("torch.__file__ :", torch.__file__)

print("\nPYTHONPATH =", os.environ.get("PYTHONPATH", ""))
print("LD_LIBRARY_PATH =", os.environ.get("LD_LIBRARY_PATH", ""))

print("\nsys.path:")
for p in sys.path:
    print("  ", p)
