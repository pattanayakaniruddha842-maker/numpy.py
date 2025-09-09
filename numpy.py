import numpy as np

# 1. Create a 5×5 matrix with values 1,2,3,…,25
mat1 = np.arange(1, 26).reshape(5, 5)
print(mat1)

# 2. Generate a 4×4 identity matrix
identity = np.eye(4)
print(identity)

# 3. Create a 1D array of numbers from 100 to 200 with step size 10
arr1 = np.arange(100, 201, 10)
print(arr1)

# 4. Random 3×3 matrix and determinant
rand_mat = np.random.rand(3, 3)
det = np.linalg.det(rand_mat)
print(rand_mat, "\nDeterminant:", det)

# 5. NumPy array of 10 random integers between 1 and 100
rand_ints = np.random.randint(1, 101, 10)
print(rand_ints)

# 6. Reshape a 1D array of size 12 into a 3×4 matrix
arr2 = np.arange(12).reshape(3, 4)
print(arr2)

# 7. Matrix multiplication
A = np.array([[1,2,3],[4,5,6],[7,8,9]])
B = np.array([[9,8,7],[6,5,4],[3,2,1]])
mat_mul = np.dot(A, B)
print(mat_mul)

# 8. Eigenvalues and eigenvectors of 2×2 matrix
M = np.array([[4, -2], [1, 1]])
eigvals, eigvecs = np.linalg.eig(M)
print("Eigenvalues:", eigvals)
print("Eigenvectors:\n", eigvecs)

# 9. Extract diagonal elements of random 5×5 matrix
rand_mat2 = np.random.rand(5, 5)
print(np.diag(rand_mat2))

# 10. Normalize a 1D array
arr3 = np.random.randint(1, 50, 10)
norm_arr = (arr3 - arr3.min()) / (arr3.max() - arr3.min())
print(norm_arr)

# 11. Sort a NumPy array by row and column
arr4 = np.random.randint(1, 50, (3, 3))
print("Row sort:\n", np.sort(arr4, axis=1))
print("Col sort:\n", np.sort(arr4, axis=0))

# 12. Indices of max and min values
print("Max index:", np.argmax(arr4))
print("Min index:", np.argmin(arr4))

# 13. Flatten a 2D array
print(arr4.ravel())
print(arr4.flatten())

# 14. Inverse of a 3×3 matrix
arr5 = np.random.rand(3, 3)
inv = np.linalg.inv(arr5)
print(inv)

# 15. Random permutation of 1 to 10
print(np.random.permutation(np.arange(1, 11)))

# 16. Replace even numbers with -1
arr6 = np.arange(21)
arr6[arr6 % 2 == 0] = -1
print(arr6)

# 17. Dot product of two arrays
x = np.array([1, 2, 3])
y = np.array([4, 5, 6])
print(np.dot(x, y))

# 18. Trace of a 5×5 random matrix
mat3 = np.random.rand(5, 5)
print(np.trace(mat3))

# 19. Split a 1D array into 3 equal parts
arr7 = np.arange(9)
print(np.split(arr7, 3))

# 20. 3D array mean across axis=0
arr8 = np.random.rand(3, 3, 3)
print(np.mean(arr8, axis=0))

# 21. Cumulative sum
arr9 = np.arange(1, 11)
print(np.cumsum(arr9))

# 22. Upper triangular matrix
mat4 = np.random.randint(1, 10, (4, 4))
print(np.triu(mat4))

# 23. Checkerboard pattern (6×6)
checker = np.indices((6, 6)).sum(axis=0) % 2
print(checker)

# 24. Element-wise sqrt of random 3×3 matrix
mat5 = np.random.rand(3, 3)
print(np.sqrt(mat5))

# 25. Reverse a 1D array of 20 elements (no slicing)
arr10 = np.arange(20)
print(np.flip(arr10))

# 26. Merge arrays vertically and horizontally
a1 = np.array([[1, 2], [3, 4]])
a2 = np.array([[5, 6], [7, 8]])
print(np.vstack((a1, a2)))
print(np.hstack((a1, a2)))

# 27. Row-wise and column-wise sum
print("Row sum:", arr4.sum(axis=1))
print("Col sum:", arr4.sum(axis=0))

# 28. Replace NaN with mean of column
arr11 = np.array([[1, np.nan, 3], [4, 5, np.nan]])
col_mean = np.nanmean(arr11, axis=0)
inds = np.where(np.isnan(arr11))
arr11[inds] = np.take(col_mean, inds[1])
print(arr11)

# 29. Cosine similarity
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
cos_sim = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
print(cos_sim)

# 30. Rotate 4×4 matrix by 90 degrees
arr12 = np.arange(16).reshape(4, 4)
print(np.rot90(arr12))

# 31. Structured array with fields (name, age, marks)
data = np.array([('Anu', 21, 85), ('Ravi', 22, 90)],
                dtype=[('name', 'U10'), ('age', 'i4'), ('marks', 'i4')])
print(data)

# 32. Rank of random 3×3 matrix
mat6 = np.random.rand(3, 3)
print(np.linalg.matrix_rank(mat6))

# 33. Normalize rows of 5×5 matrix to unit length
mat7 = np.random.rand(5, 5)
row_norm = mat7 / np.linalg.norm(mat7, axis=1, keepdims=True)
print(row_norm)

# 34. Check element-wise equality
print(np.array_equal([1, 2, 3], [1, 2, 3]))

# 35. Histogram of 1000 random numbers
arr13 = np.random.randn(1000)
hist, bins = np.histogram(arr13, bins=10)
print(hist, bins)

# 36. Broadcasting in 2D array
mat8 = np.ones((3, 3))
vec = np.array([1, 2, 3])
print(mat8 + vec)

# 37. Unique values and counts
arr14 = np.array([1, 2, 2, 3, 4, 4, 4, 5])
vals, counts = np.unique(arr14, return_counts=True)
print(vals, counts)

# 38. Pearson correlation coefficient
arr15 = np.array([1, 2, 3, 4, 5])
arr16 = np.array([5, 4, 3, 2, 1])
print(np.corrcoef(arr15, arr16)[0, 1])

# 39. Numerical gradient
arr17 = np.array([1, 2, 4, 7, 11])
grad = np.gradient(arr17)
print(grad)

# 40. Singular Value Decomposition (SVD)
mat9 = np.random.rand(3, 3)
U, S, Vt = np.linalg.svd(mat9)
print("U:", U, "\nS:", S, "\nVt:", Vt)
