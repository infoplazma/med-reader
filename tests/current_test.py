from core.utils import approx_equal

a = 11.04
b = 11.039999961853027

print(approx_equal(a, b, 0.005))
