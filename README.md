# Métodos Numéricos para Sistemas Lineares

Implementação de métodos diretos e indiretos para resolução de sistemas de equações lineares.

## Requisitos
`pip install numpy`

## Métodos Implementados

### 1. Eliminação de Gauss
- Método direto para resolução de sistemas lineares
- Inclui pivoteamento parcial para melhor estabilidade numérica
- Complexidade: O(n³)

### 2. Gauss-Seidel
- Método iterativo para resolução de sistemas lineares
- Convergência garantida para matrizes diagonalmente dominantes
- Atualiza cada variável usando os valores mais recentes disponíveis

## Observações

- O método de Gauss-Seidel pode não convergir se a matriz não for diagonalmente dominante
- Ambos os métodos verificam o resíduo final (||Ax - b||)
- Os resultados são exibidos com 6 casas decimais de precisão

## Uso

Alterar matrizes de entrada no arquivo `main.py` manualmente, este programa não é uma CLI.