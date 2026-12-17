import time
import numpy as np
from graph_fact_tools import *
import pickle

#Below we have the graphs to be factored
A = np.array([
    [1,0,1,0,0,0,0,0],
    [0,1,0,1,0,0,0,0],
    [0,0,1,1,1,1,0,0],
    [0,0,0,0,1,0,1,0],
    [0,0,0,0,0,1,0,1],
], dtype=int) # Our 4-star

# Fact() now peels off every possible building block (any splitting of a row or column into two
# parts, and merges of equal rows/columns), so the special [E, A1] input used before (2+2 splitting
# of the degree 4 vertex) is no longer needed.
input = [[A]]

print("Starting... \n")
t0 = time.perf_counter()
result = factorize(input)
t1 = time.perf_counter()
print(f"Time elapse: {t1-t0:.6f} s") # It takes me about 2 hours to run this.

# We verify that the product in every list is still the same
prod_val = all([np.array_equal(np.linalg.multi_dot(list),A) for list in result])

with open("result.pkl", "wb") as f:
    pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

# To load later:
# with open("result.pkl", "rb") as f:
#     result = pickle.load(f)

print(f"Matrix lists retain total product: {prod_val}")

print(len(result), "lists produced")
