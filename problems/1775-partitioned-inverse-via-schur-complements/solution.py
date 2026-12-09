import numpy as np

def partitioned_inverse(M, k):
    E=M[:k,:k]
    F=M[:k,k:]
    G=M[k:,:k]
    H=M[k:,k:]
    sc_h=E-F@np.linalg.inv(H)@G
    M_inv=np.block([[np.linalg.inv(sc_h), -np.linalg.inv(sc_h)@F@np.linalg.inv(H)], [-np.linalg.inv(H)@G@np.linalg.inv(sc_h), np.linalg.inv(H)+np.linalg.inv(H)@G@np.linalg.inv(sc_h)@F@np.linalg.inv(H)]])
    return M_inv

def block_slogdet(M, k):
    E=M[:k,:k]
    F=M[:k,k:]
    G=M[k:,:k]
    H=M[k:,k:]
    sc_h=E-F@np.linalg.inv(H)@G
    sign1, logdet1=np.linalg.slogdet(H)
    sign2, logdet2=np.linalg.slogdet(sc_h)
    return sign1*sign2, logdet1+logdet2

def bordered_inverse(A_inv, b, c):
    A_inv = np.array(A_inv)
    b = np.array(b).reshape(-1, 1)
    c = np.array(c)
    S = c - b.T @ A_inv @ b
    if abs(S)<10**(-12):
        raise ValueError("ValueError")
    S_inv = 1 / S.item()
    M_inv = np.block([
        [A_inv + S_inv * (A_inv @ b @ b.T @ A_inv),
         -S_inv * (A_inv @ b)],
        [-S_inv * (b.T @ A_inv),
         np.array([[S_inv]])]
    ])
    return M_inv