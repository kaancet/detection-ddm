import numpy as np
from functools import partial
from scipy.optimize import curve_fit


def nan_generator(shape:tuple):
    """_summary_

    Args:
        shape (tuple): _description_

    Returns:
        _type_: _description_
    """
    x = np.zeros(shape)
    x[:] = np.nan
    return x

def sigmoid(x_arr, x0, L, k, p_false=0):
    """
    x0 = x value of the sigmoid midpoint
    L = max value of sigmoid
    k = logistic growth rate aka steepness
    b = y-offset(if needed)
    """
    return L / (1.0 + np.exp(-k * (x_arr - x0))) + p_false

def fit_sigmoid(lin_ax, responses, p_false, bounds=None):
    fit_func = sigmoid
    
    if bounds is None:
        bounds = ([0.5, 0, 1], [1.5, 1, 5]) # [x0,L,k]
        
    fit_func_partial = partial(fit_func,p_false=p_false)
    popt,pcov = curve_fit(fit_func_partial, 
                          lin_ax, 
                          responses, 
                          p0=[1,0.5,3], 
                          bounds=bounds, 
                          maxfev=500)
    
    interp_c50 = np.interp(popt[0],lin_ax,[0,0.125,0.5])    
    fitted_p_max = popt[2]
    return popt, interp_c50, fitted_p_max

def naka_rushton(c_arr,c50,n,p_max,p_false=0):
    """
    c_arr : contrast array
    n : slope/shape parameter
    c50 : contrast giving halfway point between p_false and p_max
    p_false : probability of saying “yes” when no stimulus is present
    p_max : hit rate at high contrast
    """
    return p_false + (p_max-p_false)/(1+(c50/c_arr)**n)

def fit_naka_rushton(lin_ax, responses, p_false, bounds=None):
    
    fit_func = naka_rushton
    if bounds is None:
        bounds = ([0, 1, 0], [1, 5, 1]) # [c50,n,p_max]
    
    fit_func_partial = partial(fit_func,p_false=p_false)
    popt,pcov = curve_fit(fit_func_partial, 
                            xdata=lin_ax, 
                            ydata=responses,
                            p0=[0.7,3,1], 
                            bounds=bounds, 
                            maxfev=100)
    
    # interp_c50 = np.interp(popt[0],lin_ax,[0,12.5,50])
    # fitted_p_max = popt[2]
    return popt#, interp_c50, fitted_p_max
    
    
def bootstrap_fit(lin_ax,responses,n_boot=1000):
    params = np.zeros((n_boot,3))
    params[:] = np.nan
    interp_c50_array = []
    for i in range(n_boot):
        resampled = np.apply_along_axis(np.random.choice,0,responses,size=responses.shape[0],replace=True)
        means = np.nanmean(resampled,axis=0)
        popt,interp_c50,fitted_p_max = fit_naka_rushton(lin_ax,means,p_false=means[0])
        params[i,:] = popt
        interp_c50_array.append(interp_c50)
    return params, interp_c50_array

def bootstrap_means(lin_ax,responses,n_boot=1000):
    means = np.zeros((n_boot,3))
    means[:] = np.nan
    interp_c50_array = []
    for i in range(n_boot):
        resampled = np.apply_along_axis(np.random.choice,0,responses,size=responses.shape[0],replace=True)
        means[i,:]=np.nanmean(resampled,axis=0)
        
    return means
