import IO
import math
from copy import deepcopy

def newton_difference(matrix):
    n = len(matrix)
    F =  [[row[1] for row in matrix]]
        
    for i in range(1, n):
        tmp = []
        for j in range(n - i):
            tmp.append((F[i - 1][j + 1] - F[i - 1][j]) / (matrix[i + j][0] - matrix[j][0]))
        F.append(tmp)
    return F

def newton(matrix, n, targ):
    new_matrix = IO.get_area(matrix, n, targ)
    if new_matrix is None:
        raise ValueError("Недостаточно точек для интерполяции.")
    F = newton_difference(new_matrix)
    res = F[0][0]
    mult = 1
    for i in range(1, n):
        mult *= (targ - new_matrix[i - 1][0])
        res += mult * F[i][0]
    
    return res
    
def ermit_difference(matrix):
    n = len(matrix)
    F = [[row[1][1] for row in matrix]]
    for i in range(1, n):
        tmp = []
        for j in range(n - i):
            for k in range(j, i + j):
                if (matrix[k][0] != matrix[k + 1][0]):
                    break
            else:
                if (len(matrix[j][1]) - 2 >= i):
                    tmp.append(matrix[j][1][i + 1] / math.factorial(i))
                    continue
            tmp.append((F[i - 1][j + 1] - F[i - 1][j]) / (matrix[i + j][1][0] - matrix[j][1][0]))
        F.append(tmp)
    return F

def ermit(mat, n, x):
    new_mat = IO.get_area(mat, n, x)
    zip_mat = list(zip(range(1, n + 2), new_mat))
    new_mat = []
    i = 0
    for row in zip_mat:
        new_mat.append(row)
        num = len(row[1]) - 2 
        if num:
            new_mat.extend([deepcopy(row) for _ in range(num)])
    F = ermit_difference(new_mat)
    res = F[0][0]
    mult = 1
    for i in range(1, len(F)):
        mult *= (x - new_mat[i - 1][1][0])
        res += mult * F[i][0]
    return res
