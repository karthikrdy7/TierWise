import sys
import platform

import numpy
import pandas
import sklearn

print("===== TIERWISE ENVIRONMENT CHECK =====")

print("Python:", sys.version)
print("Architecture:", platform.machine())

print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Scikit-learn:", sklearn.__version__)

print("Environment setup successful!")
