import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from simulators import confidence95, mean_confidence_interval, simulate_hit_rate, simulate_reaction_time
from fitting import fit_naka_rushton, naka_rushton

CM = 1/2.54
# observed and simulated
COLORS = ["#019357",
          "#E332E3"]

mplstyledict = {}
mplstyledict["print"] = {
    "figure.dpi": 300,
    "figure.edgecolor": "white",
    "figure.facecolor": "white",
    "figure.figsize": (8 * CM, 8 * CM),
    "figure.frameon": False,
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlepad": 6,
    "axes.labelsize": 14,
    "axes.labelcolor": "black",
    "axes.axisbelow": True,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "ytick.major.size": 5,
    "xtick.major.size": 5,
    "ytick.minor.size": 3,
    "xtick.minor.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.color": "black",
    "ytick.color": "black",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.4,
    "grid.color": "black",
    "grid.linestyle": "--",
    "text.color": "black",
    "font.size": 15,
    "font.family": ["sans-serif"],
    "font.sans-serif": [
        "Helvetica",
        "Arial",
        "DejaVu Sans",
        "Bitstream Vera Sans",
        "Computer Modern Sans Serif",
        "Lucida Grande",
        "Verdana",
        "Geneva",
        "Lucid",
        "Avant Garde",
        "sans-serif",
    ],
    "lines.linewidth": 2,
    "lines.markersize": 10,
    "lines.markerfacecolor": "auto",
    "lines.markeredgecolor": "w",
    "lines.markeredgewidth": 1,
    "scatter.edgecolors": "face",
    "errorbar.capsize": 0,
    "image.interpolation": "none",
    "image.resample": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def set_style(styledict: str) -> None:
    """Sets the styling of the plot

    Args:
        styledict (Literal["presentation","print","presentation_dark"]): key to custom matplotlib styledicts(above)
    """
    if styledict in ["presentation", "print", "presentation_dark"]:
        plt.style.use(mplstyledict[styledict])
    else:
        try:
            plt.style.use(styledict)
        except KeyError:
            plt.style.use("default")


# def compare_rt_distributions(fit_model, df, condition_cols, n_samples):
#     """
#     Simulate RTs from a fitted PyDDM model with condition proportions
#     matching the real dataset, and compare RT distributions.

#     Parameters
#     ----------
#     fit_model : fitted pyddm Model
#     df : pandas.DataFrame
#     condition_cols : list of str, the order determines the plotting groups, row and columns. Assumes 3 elements for now
#     n_samples : int
#         Total number of simulated trials
#     """
    
#     # create figures the amount of condition_col[0]
#     figs = {}
#     for c in df[condition_cols[0]].unique():
#         temp_f, temp_axs = plt.subplots(nrows=df[condition_cols[1]].nunique(),
#                                         ncols=df[condition_cols[2]].nunique(), 
#                                         figsize=(20,20))
        
#         figs[c] = (temp_f,temp_axs)
    
    
#     # Compute empirical condition frequencies
#     grouped = df.groupby(condition_cols)
#     counts = grouped.size()
#     total_trials = len(df)

#     proportions = counts / total_trials

#     for cond_group in df[condition_cols[0]].unique():
#         f = figs[cond_group][0]
#         axs = figs[cond_group][1]
        
#         for _r,cond_row in enumerate(df[condition_cols[1]].unique()):
#             for _c,cond_col in enumerate(df[condition_cols[2]].unique()):
#                 ax = axs[_r,_c]
                
#                 cond_vals = (cond_group,cond_row,cond_col)
#                 cond = dict(zip(condition_cols,cond_vals))

#                 # Allocate number of simulated trials
#                 prop = proportions.loc[cond_vals]
#                 n_cond = int(np.round(n_samples * prop))
#                 if n_cond == 0:
#                     continue

#                 df_cond = grouped.get_group(cond_vals)

#                 # Solve model
#                 sol = fit_model.solve(conditions=cond)

#                 # Simulate
#                 sim = sol.resample(n_cond)

#                 # Extract RTs (HITs only)
#                 real_rt = df_cond[df_cond["response"] == 1]["rt"].values
#                 sim_rt = sim.choice_upper

#                 # Skip empty
#                 if len(real_rt) == 0 or len(sim_rt) == 0:
#                     continue
                
#                 bins = np.linspace(0, 1.0, 100)
            
#                 ax.hist(real_rt, bins=bins, density=True, alpha=0.5, label="Real", color=COLORS["real"])
#                 ax.hist(sim_rt, bins=bins, density=True, alpha=0.5, label="Simulated", color=COLORS["sim"])

#                 ax.set_xlabel("Reaction Time (s)",fontsize=20)
#                 ax.set_ylabel("Density",fontsize=20)
#                 ax.tick_params(labelsize=20)
#                 ax.set_ylim([0,50])
#                 # ax.legend(frameon=False)
#                 ax.set_title(cond_vals)

#                 # Optional: print hit-rate comparison
#                 real_hit = (df_cond["response"] == 1).mean()
#                 model_hit = sol.prob("hit")
                
#                 plt_text = f"Real hit: {real_hit:.3f} | Model hit: {model_hit:.3f}\n Real RT std: {np.std(real_rt):.3f} | Model RT std {np.std(sim_rt):.3f}\n Model miss (undecided): {sol.prob_undecided():.3f}"
#                 ax.text(0.4, 40, plt_text,horizontalalignment='left',verticalalignment='top',fontsize=14)
#         # plt.title(f"contrast={cond_group}")
#     return figs


def plot_reaction_times(contrast:np.ndarray,
                        rt_mat:np.ndarray,
                        ax:plt.Axes|None=None,
                        **kwargs) -> plt.Axes:
    standalone = ax is None
    if standalone:
        fig,ax = plt.subplots(1,1,figsize=kwargs.pop("figsize",(9,9)))

    # make sure the shapes match
    if not contrast.shape[0] == rt_mat.shape[0]:
        raise ValueError(f"Shape mismatch between contrast({contrast.shape[1]}) and hr_mat({rt_mat.shape[0]}) arguments")

    rt_mat = 1000*rt_mat
    nonzero_contrast = contrast[1:]
    nonzero_rt_mat = rt_mat[1:,:]
    ax.set_xscale("log")
    color = kwargs.pop("color","k")
    
    
    # plot the means and errorbars
    stat_mat = np.apply_along_axis(mean_confidence_interval,1,nonzero_rt_mat)
    
    ax.errorbar(x=nonzero_contrast,
                y=stat_mat[:,0],
                yerr=np.round(stat_mat[:,1:].T,3),
                linewidth=0,
                elinewidth=1,
                marker="o",
                color=color
                )
    
    ax.set_ylabel("Reaction time (ms)")
    ax.set_xlabel("Contrast (%)")
    # ax.set_xticks(nonzero_contrast)
    # ax.set_xticklabels(np.round(100*nonzero_contrast))
    # ax.set_xlim([0.1,1.1])
    
    ax.set_yscale("symlog")
    minor_locs = [200, 400, 600, 800]
    ax.yaxis.set_minor_locator(plt.FixedLocator(minor_locs))
    ax.yaxis.set_minor_formatter(plt.FormatStrFormatter("%d"))
    ax.yaxis.set_major_locator(ticker.FixedLocator([100, 1000, 10000]))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
    ax.set_ylim([100, 1000])
    
    return ax
    
    
def compare_reaction_times(fit_model, df:pd.DataFrame,conditions:dict|None=None, ax:plt.Axes|None=None,**kwargs) -> plt.Axes:
    
    standalone = ax is None
    if standalone:
        fig,ax = plt.subplots(1,1,figsize=kwargs.pop("figsize",(9,9)))
    
    if conditions is not None:
        grouped = df.groupby(list(conditions.keys()))
        cond_df = grouped.get_group(tuple(conditions.values()))
    else:
        cond_df = df.copy()
        conditions = {}
        
    contrasts = np.sort(cond_df["contrast"].unique())
    
    # get the contrast with most trials
    max_trial = cond_df.groupby("contrast").count().max()["rt"]
    
    rt_mat = np.empty((contrasts.shape[0], # contrast count
                       max_trial,          # trial RT
                       2))                 # observed, simulated
    rt_mat[:] = np.nan
    
    for i,c in enumerate(contrasts):
        sim_cond = conditions.copy()
        sim_cond["contrast"] = c
        cond_df_contrast = cond_df[cond_df["contrast"]==c]
        real_hit_rt = cond_df_contrast[cond_df_contrast["response"] == 1]["rt"]
    
        rt_mat[i,:len(real_hit_rt),0] = real_hit_rt.values
        
        rt_mat[i,:len(real_hit_rt),1] = simulate_reaction_time(model=fit_model, conditions=sim_cond, n_samples=len(real_hit_rt))
    
    for d in range(rt_mat.shape[2]):
        rt = rt_mat[:,:,d]
        
        ax = plot_reaction_times(contrast=contrasts,
                                 rt_mat=rt,
                                 ax=ax,
                                 color=COLORS[d])
        
    return ax


def plot_hit_rates(contrast:np.ndarray, 
                   hr_mat:np.ndarray, 
                   ax:plt.Axes|None=None,
                   do_fit:bool=True,
                   **kwargs) -> plt.axes:
    """Plot a 

    Args:
        contrast (np.ndarray): a list of contrasts (1, N)
        hr_mat (np.ndarray): A matrix that has the hit rates, lower CI and upper CI for contrast levels (N, 3)
        ax (plt.Axes | None, optional): An axes to plot in, creates a new one if None. Defaults to None.
        do_fit (bool, optional): Whther or not to do a Naka-Rushton fit. Defaults to True.

    Raises:
        ValueError: Shape mismatch between contrast and hr_mat will throw an error (1,N) == (N,3)

    Returns:
        plt.axes: Plotted axes object
    """
    
    standalone = ax is None
    if standalone:
        fig,ax = plt.subplots(1,1,figsize=kwargs.pop("figsize",(9,9)))

    # make sure the shapes match
    if not contrast.shape[0] == hr_mat.shape[0]:
        raise ValueError(f"Shape mismatch between contrast({contrast.shape[1]}) and hr_mat({hr_mat.shape[0]}) arguments")
    
    nonzero_contrast = contrast[1:]
    nonzero_hr_mat = hr_mat[1:,:]
    ax.set_xscale("log")
    color = kwargs.pop("color","k")
    ax.errorbar(x=nonzero_contrast,
                y=nonzero_hr_mat[:,0],
                yerr=np.round(nonzero_hr_mat[:,1:].T,3),
                linewidth=0,
                elinewidth=1,
                marker="o",
                color=color
                )
    
    if do_fit:
        #assumes 0# is also there
        popt = fit_naka_rushton(nonzero_contrast, nonzero_hr_mat[:,0], p_false=hr_mat[0,0])
        x_fit1 = np.linspace(nonzero_contrast[0], nonzero_contrast[1], 50)
        x_fit2 = np.linspace(nonzero_contrast[1], nonzero_contrast[-1], 50)
        x_fit = np.concatenate((x_fit1,x_fit2[1:]))
        # x_fit = np.linspace(contrast[0], contrast[-1], 50)
        y_fit = naka_rushton(x_fit, *popt, p_false=hr_mat[0,0])
        ax.plot(x_fit,y_fit,
                linewidth=2,
                color=color,
                zorder=0
                )
    
    ax.set_ylabel("Hit rate (%)")
    ax.set_xlabel("Contrast (%)")
    # ax.set_xticks(nonzero_contrast)
    # ax.set_xticklabels(np.round(100*nonzero_contrast))
    ax.set_ylim([0,1.01])
    # ax.set_xlim([0.1,1.1])
    ax.set_yticks([0,0.25,0.5,0.75,1.0])
    ax.set_yticklabels([0,25,50,75,100])
    
    return ax

def compare_hit_rates(fit_model, df:pd.DataFrame, conditions:dict|None=None, ax:plt.Axes|None=None,**kwargs):
    
    standalone = ax is None
    if standalone:
        fig,ax = plt.subplots(1,1,figsize=kwargs.pop("figsize",(9,9)))
    
    if conditions is not None:
        grouped = df.groupby(list(conditions.keys()))
        cond_df = grouped.get_group(tuple(conditions.values()))
    else:
        cond_df = df.copy()
        conditions = {}
        
    contrasts = np.sort(cond_df["contrast"].unique())
    
    hr_mat = np.empty((contrasts.shape[0], # contrast count
                       3,                  # hr, CI lower, CI upper 
                       2))                 # observed, simulated
    hr_mat[:] = np.nan
    for i,c in enumerate(contrasts):
        sim_cond = conditions.copy()
        sim_cond["contrast"] = c
        cond_df_contrast = cond_df[cond_df["contrast"]==c]
        
        real_hit = len(cond_df_contrast[cond_df_contrast["response"] == 1])
        real_miss = len(cond_df_contrast[cond_df_contrast["response"].isna()])
        real_conf_upper, real_hr, real_conf_lower = confidence95(real_hit, real_miss)
        hr_mat[i,:,0] = np.array([real_hr, real_conf_lower, real_conf_upper])
        
        sim_arr = simulate_hit_rate(model=fit_model, conditions=sim_cond, n_samples=len(cond_df_contrast))
        hr_mat[i,:,1] = sim_arr
        
    
    for d in range(hr_mat.shape[2]):
        hr = hr_mat[:,:,d]
        
        ax = plot_hit_rates(contrast=contrasts,
                            hr_mat=hr,
                            ax=ax,
                            color=COLORS[d])
        
        
    return ax

