def input_func(file_name):
    matrix = []
    with open(file_name, "r", encoding="utf-8") as file:
        next(file)
        for line in file:
            matrix.append(list(map(float, line.split())))
    return sorted(matrix, key=lambda x: x[0])


def get_area(matrix,n, x):
    size = len(matrix)
    if (n > size):
        return None
    elif (n == size):
        return matrix
    i = 1
    while (i < size) and (x > matrix[i][0]):
        i += 1
    j = i - 1
    res = []
    len_res = 0
    while (len_res < n):
        if (i >= size and j < 0):
            return None
        if (j >= 0):
            res.append(matrix[j])
            j -= 1
            len_res += 1    
        if (len_res < n) and (i < size):
            res.append(matrix[i])
            i += 1
            len_res += 1 
    return sorted(res, key=lambda x: x[0])

def print_matrix(matrix):
    for line in matrix:
        for elem in line:
            print(elem, end="      ")
        print()
