import numpy as np

def eliminacao_gaussiana(A, b):
    """
    Input:
        A: matriz de coeficientes (n x n)
        b: vetor de termos independentes (n x 1)
    
    Output:
        x: vetor solução
    """
    
    n = len(b)
    Ab = np.concatenate([A, b.reshape(-1, 1)], axis=1).astype(float)
    
    for k in range(n - 1):
        max_idx = np.argmax(np.abs(Ab[k:n, k])) + k
        if max_idx != k:
            Ab[[k, max_idx]] = Ab[[max_idx, k]]
        
        if abs(Ab[k, k]) < 1e-10:
            raise ValueError("Sistema não possui solução única")
        
        for i in range(k + 1, n):
            factor = Ab[i, k] / Ab[k, k]
            Ab[i, k:] -= factor * Ab[k, k:]
    
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i+1:n], x[i+1:n])) / Ab[i, i]
    
    return x
