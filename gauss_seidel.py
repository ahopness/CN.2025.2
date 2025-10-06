import numpy as np

def gauss_seidel(A, b, x0, precision, max_iter=1000):
    """
    Input:
        A: matriz de coeficientes (n x n)
        b: vetor de termos independentes (n x 1)
        x0: aproximação inicial
        precision: precisão desejada (critério de parada)
        max_iter: número máximo de iterações
    
    Output:
        x: vetor solução
        iterations: número de iterações realizadas
    """

    n = len(b)
    x = x0.copy()
    x_new = np.zeros(n)
    

    def _eh_diagonalmente_dominante(A):
        n = A.shape[0]
        for i in range(n):
            diagonal = abs(A[i, i])
            sum_row = np.sum(np.abs(A[i, :])) - diagonal
            if diagonal <= sum_row:
                return False
        return True
    if not _eh_diagonalmente_dominante(A):
        print("Aviso: matriz não é diagonalmente dominante. Convergência não garantida.")
    
    for iteration in range(max_iter):
        for i in range(n):
            sum1 = np.dot(A[i, :i], x_new[:i])
            sum2 = np.dot(A[i, i+1:], x[i+1:])
            x_new[i] = (b[i] - sum1 - sum2) / A[i, i]
        
        if np.linalg.norm(x_new - x, ord=np.inf) < precision:
            return x_new, iteration + 1
        
        x = x_new.copy()
    
    print(f"Aviso: número máximo de iterações ({max_iter}) atingido")
    return x_new, max_iter
