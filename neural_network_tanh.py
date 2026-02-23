import numpy as np

np.random.seed(42)

w1 = np.random.uniform(-0.5, 0.5)
w2 = np.random.uniform(-0.5, 0.5)
w3 = np.random.uniform(-0.5, 0.5)
w4 = np.random.uniform(-0.5, 0.5)
w5 = np.random.uniform(-0.5, 0.5)
w6 = np.random.uniform(-0.5, 0.5)
w7 = np.random.uniform(-0.5, 0.5)
w8 = np.random.uniform(-0.5, 0.5)

b1 = 0.5
b2 = 0.7

i1 = 0.05
i2 = 0.10

net_h1 = i1 * w1 + i2 * w3 + b1
net_h2 = i1 * w2 + i2 * w4 + b1
h1 = np.tanh(net_h1)
h2 = np.tanh(net_h2)

net_o1 = h1 * w5 + h2 * w7 + b2
net_o2 = h1 * w6 + h2 * w8 + b2
o1 = np.tanh(net_o1)
o2 = np.tanh(net_o2)

print(" Neural Network with tanh activation ")
print(f"Inputs: i1 = {i1}, i2 = {i2}")
print(f"Biases: b1 = {b1}, b2 = {b2}")
print("\nWeights (random [-0.5, 0.5]):")
print(f"w1={w1:.6f}, w2={w2:.6f}, w3={w3:.6f}, w4={w4:.6f}")
print(f"w5={w5:.6f}, w6={w6:.6f}, w7={w7:.6f}, w8={w8:.6f}")
print("\nFinal Outputs:")
print(f"o1 = {o1:.6f}")
print(f"o2 = {o2:.6f}")
