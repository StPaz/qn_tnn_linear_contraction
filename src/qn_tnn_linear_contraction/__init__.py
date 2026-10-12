"""
Optimal linear contraction ordering for U(1)-symmetric tree tensor networks under
the qn-cost.

Notation used throughout the package, in docstrings and in the examples:
every measured quantity is written  ``name(object ; legs)(charges)``  --  *what* is
measured, *through which legs*, *at which charges*.  Without the final group it is a
whole table; with it, one number.

    d(e)(q)                 dimension of leg e at charge q
    t(S ; e1, .., ek)(q1, .., qk)
                            the size of the cluster S, capped on the listed legs:
                            no legs -> the qn size #qn(S); one leg -> the capped
                            size per charge; two legs -> the doubly capped size
                            per charge pair
    W(S ; e)(q)             the unit price of the subsequence S entered through e
    D(U,V ; e_U,e_V)(q,q')  the interchange matrix of two candidates
    Delta = < t(A ; e_U,e_V) , D(U,V ; e_U,e_V) >
                            the interchange difference after the prefix A
"""
