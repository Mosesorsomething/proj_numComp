# prem
import numpy as np
np.windows = np.lib.stride_tricks.sliding_window_view
from math import factorial

def lagrange(val, define_vec, y_val):
    # val = 0.6
    # define_vec = [0.3, 0.5, 0.7]
    # y_val = [0.404958, 0.824361, 1.40963]
    interpolated_val = 0
    multip_term = 1
    n = len(define_vec) - 1

    for i in range(n + 1):
        lagg = 1
        for j in range(n + 1):
            if j != i:
                lagg = lagg * (val - define_vec[j]) / (define_vec[i] - define_vec[j])
        interpolated_val = interpolated_val + lagg * y_val[i]

    for i in range(n + 1):
        multip_term = multip_term * (val - define_vec[i])

    err = multip_term / factorial(n + 1)
    return err, interpolated_val

def check_lagrange(deriv_val, vec_x, vec_y,numPoints):
    # can alternate between quadratic or cubic interpolation (2, 3 (or any other number, but for sake of this project just cube/quad))
    vec_x = np.asarray(vec_x, dtype=float)
    vec_y = np.asarray(vec_y, dtype=float)
    # numPoints = 2;
    # don't interpolate values that already exist.
    matches = np.flatnonzero(vec_x == deriv_val)
    if matches.size > 0:
        return vec_y[matches[0]]

    # Find the part where the chosen value is greater than. This is where we place the value.
    greater = np.flatnonzero(vec_x > deriv_val)
    if greater.size > 0:
        col = greater[0]
    else:
        col = len(vec_x)
    start = max(0, col - numPoints)
    #track the ending to make sure we dont go out of bounds
    end = min(len(vec_x) - 1, start + numPoints)
    # cubic interpolation (might change)
    start = end - numPoints                        
    x_pts = vec_x[start:end + 1]         
    y_pts = vec_y[start:end + 1]
    return lagrange(deriv_val, x_pts, y_pts)

# human translated from BQN
def Trapezoidal(h,xf):
	x,f=xf
	return np.sum(f[:-1]+f[1:])/2*h

def Simpson(h,xf):
	x,f=xf
	return (np.windows(f,3)[::2]*[1,4,1]).ravel().sum()/3*h
