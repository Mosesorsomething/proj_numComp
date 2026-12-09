import numpy as np

def read_vector(prompt):
    # MATLAB's input() accepts things like [1 2 3]; this accepts [1 2 3] or [1, 2, 3]
    text = input(prompt)
    text = text.replace('[', ' ').replace(']', ' ').replace(',', ' ').replace(';', ' ')
    return np.array([float(t) for t in text.split()])

#------------------------------
# Numerical Differentiation:
#------------------------------

def Derivative(x, f, h, flag, interp):
    x0 = float(input('x0 = '))  # User enters the point where the derivative is to be evaluated
    if flag == 1:  # 2-point forward difference, uses x0 and x0+h
        f0 = GetValue(x0, x, f, interp)
        f1 = GetValue(x0 + h, x, f, interp)
        d = (f1 - f0) / h
    elif flag == 2:  # 3-point forward difference, uses x0, x0+h and x0+2h
        f0 = GetValue(x0, x, f, interp)
        f1 = GetValue(x0 + h, x, f, interp)
        f2 = GetValue(x0 + 2*h, x, f, interp)
        d = (-f2 + 4*f1 - 3*f0) / (2*h)
    elif flag == 3:  # 3-point centered difference, uses x0-h and x0+h
        fm = GetValue(x0 - h, x, f, interp)
        fp = GetValue(x0 + h, x, f, interp)
        d = (fp - fm) / (2*h)
    else:
        raise ValueError('flag is incorrect')

    return d

#----------------------------------------------------------------------
# Finds f at a point using the table if the value is given.
# Otherwise it interpolates the missing value using the Lagrange method.
#----------------------------------------------------------------------

def GetValue(xp, x, f, interp):
    if interp != 1 and interp != 2:
        raise ValueError('interpolation type is incorrect')

    k = np.flatnonzero(x == xp)

    if k.size > 0:
        fp = f[k[0]]
    else:
        if interp == 1:  # Quadratic interpolation
            m = 3
        else:  # Cubic interpolation
            m = 4

        if len(x) < m:
            raise ValueError('Not enough data points for this interpolation')

        order = np.argsort(np.abs(x - xp), kind='stable')
        idx = order[:m]
        fp, _ = Lagrange(xp, x[idx], f[idx])

    return fp

#-----------------
# Lagrange Method:
#-----------------

def Lagrange(z, x, f):
    if len(x) != len(f):
        raise ValueError('x and f must have the same number of entries')

    n = len(x) - 1
    Interpolated_Value = 0.0
    Error = 1.0
    Nfact = 1

    for i in range(n + 1):
        Error = Error * (z - x[i])
        Nfact = Nfact * (i + 1)
        Lagrangian = 1.0

        for j in range(n + 1):
            if j != i:
                Lagrangian = Lagrangian * (z - x[j]) / (x[i] - x[j])

        Interpolated_Value = Interpolated_Value + Lagrangian * f[i]

    Error = Error / Nfact
    return Interpolated_Value, Error

#------------------------------
# Main program
#------------------------------

if __name__ == '__main__':
    print('Enter a vector of x-values where the function is defined (ex. [# # #])')
    x = read_vector('x-vector: ')

    print('Enter a vector with the corresponding y-values')
    f = read_vector('f-vector: ')

    h = float(input('Enter the step (h): '))

    print('Which numerical differentiation formula would you like to use:')
    print('  (1) 2-point Forward Difference')
    print('  (2) 3-point Forward Difference')
    print('  (3) 3-point Centered Difference')
    flag = int(input('Please enter your number choice: '))

    print('Which interpolation should be used to find any missing values of f:')
    print('  (1) Quadratic')
    print('  (2) Cubic')
    interp = int(input('Please enter your number choice: '))

    d = Derivative(x, f, h, flag, interp)

    print(f'The derivative is: {d:.6f}')