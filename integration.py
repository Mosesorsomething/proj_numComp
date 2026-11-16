# prem
import numpy as np
np.windows = np.lib.stride_tricks.sliding_window_view

# human translated from BQN
def Trapezoidal(h,xf):
	x,f=xf
	return np.sum(f[:-1]+f[1:])/2*h

def Simpson(h,xf):
	x,f=xf
	return (np.windows(f,3)[::2]*[1,4,1]).ravel().sum()/3*h
