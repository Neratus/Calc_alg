import interpolation as inter

def reverse_newton(matrix, n, y):
    reverse_matrix = []
    for row in matrix:
        cur = []
        
        cur.append(row[1])
        cur.append(row[0])
        
        if (len(row) >= 3):
            cur.append((1 / row[2]))
        if (len(row) >= 4):
            cur.append(row[3] / row[2] ** 3)
            
        for order in range(4, len(row) + 1):
            if len(row) >= order + 1: 
                cur.append(row[order] / (row[2] ** (order + 1)))
                
        reverse_matrix.append(cur)
    
    return inter.newton(reverse_matrix, n, y)


def reverse_ermit(matrix, n, y):
    reverse_matrix = []
    for row in matrix:
        cur = []
        
        cur.append(row[1])
        cur.append(row[0])
        
        if (len(row) >= 3):
            cur.append((1 / row[2]))
        if (len(row) >= 4):
            cur.append(row[3] / row[2] ** 3)
            
        for order in range(4, len(row) + 1):
            if len(row) >= order + 1: 
                cur.append(row[order] / (row[2] ** (order + 1)))
                
        reverse_matrix.append(cur)
    
    return inter.ermit(reverse_matrix, n, y)

def get_system_root_newton(matrix_1, matrix_2, n):
    matr = []
    for row in matrix_1:
        matr.append([row[0], inter.newton(matrix_2, n, row[0]) - row[1]])
    
    for row in matrix_2:
        matr.append([row[0], row[1] - inter.newton(matrix_1, n, row[0])])
    
    return reverse_newton(sorted(matr), n, 0)