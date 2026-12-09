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

 

    #print('Enter the point where you want the derivative (x0)') 

    x0 = float(input('x0 = '))                      # User enters the point where the derivative is to be evaluated 

 

    if flag == 1:                                   # 2-point forward difference, uses x0 and x0+h 

        f0 = GetValue(x0, x, f, interp)             # f(x0), found in the table or interpolated 

        f1 = GetValue(x0 + h, x, f, interp)         # f(x0+h), found in the table or interpolated 

        d = (f1 - f0) / h                           # (f(x0+h) - f(x0)) / h 

    elif flag == 2:                                 # 3-point forward difference, uses x0, x0+h and x0+2h 

        f0 = GetValue(x0, x, f, interp)             # f(x0) 

        f1 = GetValue(x0 + h, x, f, interp)         # f(x0+h) 

        f2 = GetValue(x0 + 2*h, x, f, interp)       # f(x0+2h) 

        d = (-f2 + 4*f1 - 3*f0) / (2*h)             # (-f(x0+2h) + 4f(x0+h) - 3f(x0)) / 2h 

    elif flag == 3:                                 # 3-point centered difference, uses x0-h and x0+h 

        fm = GetValue(x0 - h, x, f, interp)         # f(x0-h) 

        fp = GetValue(x0 + h, x, f, interp)         # f(x0+h) 

        d = (fp - fm) / (2*h)                       # (f(x0+h) - f(x0-h)) / 2h 

    else: 

        raise ValueError('flag is incorrect')       # Only 1, 2 and 3 are valid methods 

 

    return d 

 

#---------------------------------------------------------------------- 

# Finds f at a point using the table if the value is given. 

# Otherwise it interpolates the missing value using the Lagrange method. 

#---------------------------------------------------------------------- 

 

def GetValue(xp, x, f, interp): 

 

    if interp != 1 and interp != 2:                 # Only quadratic (1) or cubic (2) interpolation is allowed 

        raise ValueError('interpolation type is incorrect') 

 

    k = np.flatnonzero(x == xp)                     # Position of xp in the table, empty if it is missing 

 

    if k.size > 0:                                  # The value is given, so no interpolation is necessary 

        fp = f[k[0]] 

    else:                                           # The value is missing, so we interpolate it 

        if interp == 1:                             # Quadratic interpolation 

            m = 3                                   # Lagrange uses 3 table points for a quadratic 

        else:                                       # Cubic interpolation 

            m = 4                                   # Lagrange uses 4 table points for a cubic 

        if len(x) < m:                              # Not enough data points to build the polynomial 

            raise ValueError('Not enough data points for this interpolation') 

        order = np.argsort(np.abs(x - xp), kind='stable')   # Sort the table points by their distance to xp 

        idx = order[:m]                             # Keep the m nearest points to xp 

        fp, _ = Lagrange(xp, x[idx], f[idx])        # Interpolate f at xp using only those points 

 

    return fp 

 

#----------------- 

# Lagrange Method: 

#----------------- 

 

def Lagrange(z, x, f): 

 

    if len(x) != len(f):                            # Every x-value needs exactly one function value 

        raise ValueError('x and f must have the same number of entries') 

 

    n = len(x) - 1                                  # Counts how many data points were entered 

    Interpolated_Value = 0.0                        # The running total for the answer 

    Error = 1.0                                     # The running product for the error expression 

    Nfact = 1                                       # The running product for the factorial 

 

    for i in range(n + 1): 

        Error = Error * (z - x[i])                  # Multiply the next factor (z - x_i) 

        Nfact = Nfact * (i + 1)                     # After the loop this equals (n+1)! 

        Lagrangian = 1.0                            # Reset the basis polynomial L_i(z) for this i 

        for j in range(n + 1):                      # Loops over every data point 

            if j != i:                              # Skips j = i, since that factor is excluded from L_i 

                Lagrangian = Lagrangian * (z - x[j]) / (x[i] - x[j])    # Multiply the Lagrangian with (z - x_j)/(x_i - x_j) 

        Interpolated_Value = Interpolated_Value + Lagrangian * f[i]     # Adds L_i(z) * f(x_i) to the sum 

 

    Error = Error / Nfact                           # Divide the product by (n+1)! to get the error expression 

    return Interpolated_Value, Error



#------------------------------

# Main program

#------------------------------



if __name__ == '__main__':

    print('Enter a vector of x-values where the function is defined (ex. [# # #])')    # These next few lines ask the user to enter the x-values, y-values, and the step size

    x = read_vector('x-vector: ')

    print('Enter a vector with the corresponding y-values')

    f = read_vector('f-vector: ')

    h = float(input('Enter the step (h): '))



    print('Which numerical differentiation formula would you like to use:')     # Asking the user which numerical diff method they want to use

    print('  (1) 2-point Forward Difference')

    print('  (2) 3-point Forward Difference')

    print('  (3) 3-point Centered Difference')

    flag = int(input('Please enter your number choice: '))            # User picks the method



    print('Which interpolation should be used to find any missing values of f:')

    print('  (1) Quadratic')

    print('  (2) Cubic')

    interp = int(input('Please enter your number choice: '))          # User picks the degree of the interpolating polynomial



    d = Derivative(x, f, h, flag, interp)           # Call the Derivative function defined above



    print(f'The derivative is: {d:.6f}')            # Prints the derivative value
