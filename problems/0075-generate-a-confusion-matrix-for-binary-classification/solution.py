
from collections import Counter

def confusion_matrix(data):
    # Implement the function here
    TP = Counter(row[0] for row in data if row[1] == row[0] == 1) 
    FN = Counter(row[0] for row in data if row[1] != row[0] == 1)
    FP = Counter(row[0] for row in data if row[1] != row[0] == 0)
    TN = Counter(row[0] for row in data if row[1] == row[0] == 0)
    return [[TP[1], FN[1]], [FP[0], TN[0]]]

