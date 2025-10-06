import numpy as np

from eliminacao_gaussiana import *
from gauss_seidel import *

def exemplo_metodo_direto():
    print("Método direto: Eliminação Gaussiana")
    
    A = np.array([
        [3.0, -0.1, -0.2],
        [0.1, 7.0, -0.3],
        [0.3, -0.2, 10.0]
    ])
    b = np.array([7.85, -19.3, 71.4])
    
    print("\nSistema:")
    for i in range(len(b)):
        equation = " + ".join([f"{A[i,j]:.2f}*x{j+1}" for j in range(len(b))])
        print(f"{equation} = {b[i]:.2f}")
    
    x = eliminacao_gaussiana(A, b)
    
    print("\nSolução:")
    for i, val in enumerate(x):
        print(f"x{i + 1} = {val:.6f}")
    
    residuo = np.linalg.norm(A @ x - b)
    print(f"\nResíduo: {residuo:.2e}")


def exemplo_metodo_indireto():
    print("\n")
    print("Método Indireto: Gauss-Seidel")
    
    # exemplo diagonalmente dominante
    A = np.array([
        [10.0, -1.0, 2.0],
        [-1.0, 11.0, -1.0],
        [2.0, -1.0, 10.0]
    ])
    b = np.array([6.0, 25.0, -11.0])
    x0 = np.array([0.0, 0.0, 0.0])
    precision = 0.0001
    
    print("\nSistema:")
    for i in range(len(b)):
        equation = " + ".join([f"{A[i,j]:.2f}*x{j+1}" for j in range(len(b))])
        print(f"{equation} = {b[i]:.2f}")
    
    print(f"\nAproximação inicial: {x0}")
    print(f"Precisão: {precision}")
    
    x, iterations = gauss_seidel(A, b, x0, precision)
    
    print("\nSolução:")
    for i, val in enumerate(x):
        print(f"x{i + 1} = {val:.6f}")
    
    print(f"\nNúmero de iterações: {iterations}")
    
    residuo = np.linalg.norm(A @ x - b)
    print(f"Resíduo: {residuo:.2e}")


if __name__ == "__main__":
    exemplo_metodo_direto()
    exemplo_metodo_indireto()

