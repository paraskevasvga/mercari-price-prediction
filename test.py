import sys
import numpy as np
import pandas as pd

print("Python executable:", sys.executable)
print("Python version:", sys.version.split()[0])
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

data = pd.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]})
print("\nDemo DataFrame:")
print(data)
