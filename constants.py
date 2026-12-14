"""SQC constants utilities, derived from the original and scoped by PAPER_PARITY.md."""
import numpy as np

SQC_CONSTANTS_TABLE = {2: [1.880, 1.128, 0, 3.267, 0.7979], 3: [1.023, 1.693, 0, 2.574, 0.8862],
                       4: [0.729, 2.059, 0, 2.282, 0.9213], 5: [0.577, 2.326, 0, 2.114, 0.9400],
                       6: [0.483, 2.534, 0, 2.004, 0.9515], 7:[0.419, 2.704, 0.076, 1.924, 0.9594],
                       8:[0.373, 2.847, 0.136, 1.864, 0.9650], 9:[0.337, 2.970, 0.184, 1.816, 0.9693],
                       10:[0.308, 3.078 , 0.223, 1.777, 0.973],20:[0.180, 3.735, 0.415, 1.585, 0.987],
                       30:[0.134, 4.086, 0.491, 1.509, 0.991]}

def get_const(const_name, n):
    """Retrieve SQC constant (A2, d2, D3, D4, c4) for given sample size n."""
    #Direct lookup if n is in table
    if n in SQC_CONSTANTS_TABLE:
        idx = ['A2', 'd2', 'D3', 'D4', 'c4'].index(const_name)
        return SQC_CONSTANTS_TABLE[n][idx]
    #Approximations for larger n
    if const_name == 'c4' and n > 5: return (4*n - 4)/(4*n - 3)
    if const_name == 'd2' and n > 5: return np.sqrt(2*np.log(n)) # Rough approx
    print(f"Warning: SQC Constant {const_name} for n={n} not found, using None.")
    return None
