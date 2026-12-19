"""Compare Gaussian Process Regression and Relevance Vector Machines on 1-D sinc data."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn_rvm import EMRVR
from skrvm import RVR


def generate_training_data(
    num_samples: int,
    noise_level: float,
    training_data_range: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate noisy samples of the sinc function on a symmetric interval."""
    rng = np.random.default_rng(seed)

    X = training_data_range * (0.5 - rng.random((num_samples, 1)))
    y = np.sinc(X).ravel()
    y += noise_level * 2 * (0.5 - rng.random(X.shape[0]))

    return X, y


def get_plot_params() -> dict[str, float]:
    """Return the axis limits shared by every plot."""
    plot_params = dict()

    plot_params['x_high'] = 25
    plot_params['x_low'] = -plot_params['x_high']

    plot_params['y_high'] = 1.2
    plot_params['y_low'] = -0.7

    return plot_params


def get_relevant_vectors(
    X: np.ndarray,
    y: np.ndarray,
    model: object,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the (X, y) pairs of the model's relevance vectors, or None if it has none.

    sklearn_rvm exposes relevance_ as integer indices into the training data,
    whereas skrvm exposes them as float abscissas; the dtype tells the two apart.
    """
    relevance = getattr(model, 'relevance_', None)
    if relevance is None:
        return None

    relevance = np.asarray(relevance).ravel()
    if np.issubdtype(relevance.dtype, np.integer):
        relevance_vectors_idx = relevance
    else:
        relevance_vectors_idx = np.isin(X.ravel(), relevance).nonzero()[0]

    return X[relevance_vectors_idx], y[relevance_vectors_idx]


def plot_relevant_vectors(
    X: np.ndarray,
    y: np.ndarray,
    model: object,
    model_name: str = 'RVR',
    circle_size: float = 80,
    edgecolors: str = 'navy',
    ax: Axes | None = None,
) -> None:
    """Highlight the model's relevance vectors on the given axes."""
    relevant = get_relevant_vectors(X, y, model)
    if relevant is None:
        return

    X_relevant, y_relevant = relevant

    if ax is None:
        scatter_fun = plt.scatter
    else:
        scatter_fun = ax.scatter

    scatter_fun(X_relevant,
                y_relevant,
                s=circle_size,
                facecolors='none',
                edgecolors=edgecolors,
                label='relevance vectors ({})'.format(model_name))


def plot_results(
    X: np.ndarray,
    y: np.ndarray,
    rvr,
    gpr,
    X_plot: np.ndarray,
    y_rvr: np.ndarray,
    y_gpr: np.ndarray,
    rvr_name: str = 'RVR',
    gpr_name: str = 'GPR',
    title: str = '',
    y_rvr_std: np.ndarray | None = None,
    y_gpr_std: np.ndarray | None = None,
    rvr_color: str = 'navy',
    gpr_color: str = 'darkorange',
    ground_truth_color: str = 'darkgreen',
    ax: Axes | None = None,
) -> None:
    """Plot the training data, the ground truth, and both models' predictions.

    Either model may be a relevance vector machine; models without relevance
    vectors (such as GPR) simply get no highlighted vectors.
    """
    plot_params = get_plot_params()

    show_immediately = ax is None

    if show_immediately:
        fig, ax = plt.subplots(1, 1, figsize=(15, 7))
    lw = 2

    ax.scatter(X, y, c='k', alpha=0.1, label='data')

    ax.plot(X_plot, np.sinc(X_plot), color=ground_truth_color, lw=lw, label='True')

    label_text = '{} ({})'.format(rvr_name, rvr.kernel)
    ax.plot(X_plot, y_rvr, color=rvr_color, lw=lw, label=label_text)
    if y_rvr_std is not None:
        ax.fill_between(X_plot[:, 0], y_rvr - y_rvr_std, y_rvr + y_rvr_std, color=rvr_color, alpha=0.2)

    plot_relevant_vectors(X,
                          y,
                          model=rvr,
                          model_name=rvr_name,
                          circle_size=80,
                          edgecolors=rvr_color,
                          ax=ax)

    label_text = '{} ({})'.format(gpr_name, gpr.kernel)
    ax.plot(X_plot, y_gpr, color=gpr_color, lw=lw, label=label_text)
    if y_gpr_std is not None:
        ax.fill_between(X_plot[:, 0], y_gpr - y_gpr_std, y_gpr + y_gpr_std, color=gpr_color, alpha=0.2)

    plot_relevant_vectors(X,
                          y,
                          model=gpr,
                          model_name=gpr_name,
                          circle_size=50,
                          edgecolors=gpr_color,
                          ax=ax)

    if show_immediately:
        ax.set_xlabel('data')
    ax.set_ylabel('target')
    ax.set_xlim(plot_params['x_low'], plot_params['x_high'])
    ax.set_ylim(plot_params['y_low'], plot_params['y_high'])
    ax.set_title(title)
    ax.legend(loc='best', scatterpoints=1, prop={'size': 8})
    if show_immediately:
        plt.show()


def benchmark(
    num_samples: int = 100,
    noise_level: float = 0.1,
    training_data_range: float = 10,
    num_figures: int = 2,
    num_plot_points: int = 10000,
    seed: int = 0,
) -> Figure:
    """Fit GPR and both RVR implementations, then plot their predictions."""
    X, y = generate_training_data(num_samples, noise_level, training_data_range, seed=seed)

    gpr = GaussianProcessRegressor(kernel=RBF() + WhiteKernel())
    gpr.fit(X, y)

    rvr = RVR(kernel='rbf')
    rvr.fit(X, y)

    emrvr = EMRVR(kernel='rbf', gamma='auto')
    emrvr.fit(X, y)

    plot_params = get_plot_params()
    X_plot = np.linspace(plot_params['x_low'], plot_params['x_high'], num_plot_points)[:, None]

    y_gpr, y_gpr_std = gpr.predict(X_plot, return_std=True)

    y_rvr = rvr.predict(X_plot)
    y_rvr_std = None

    y_emrvr, y_emrvr_std = emrvr.predict(X_plot, return_std=True)

    fig, axs = plt.subplots(num_figures, 1, figsize=(15, 7), squeeze=False)
    axs = axs.ravel()

    print('Plotting {} subplots.'.format(len(axs)))

    title_suffix = 'samples={}, noise={:.2g}, range={:g}'.format(
        num_samples,
        noise_level,
        training_data_range,
    )

    plot_results(X, y, emrvr, gpr, X_plot, y_emrvr, y_gpr,
                 rvr_name='sklearn_rvm', gpr_name='GPR',
                 title='sklearn_rvm vs. GPR ({})'.format(title_suffix),
                 y_rvr_std=y_emrvr_std, y_gpr_std=y_gpr_std,
                 rvr_color='navy', gpr_color='darkorange',
                 ax=axs[0])

    if len(axs) > 1:
        plot_results(X, y, emrvr, rvr, X_plot, y_emrvr, y_rvr,
                     rvr_name='sklearn_rvm', gpr_name='skrvm',
                     title='sklearn_rvm vs. skrvm ({})'.format(title_suffix),
                     y_rvr_std=y_emrvr_std, y_gpr_std=y_rvr_std,
                     rvr_color='navy', gpr_color='purple',
                     ax=axs[1])

    if len(axs) > 2:
        plot_results(X, y, rvr, gpr, X_plot, y_rvr, y_gpr,
                     rvr_name='skrvm', gpr_name='GPR',
                     title='skrvm vs. GPR ({})'.format(title_suffix),
                     y_rvr_std=y_rvr_std, y_gpr_std=y_gpr_std,
                     rvr_color='purple', gpr_color='darkorange',
                     ax=axs[2])

    return fig


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the benchmark."""
    parser = argparse.ArgumentParser(
        description='Compare Gaussian Process Regression and Relevance Vector Machines on noisy sinc data.'
    )
    parser.add_argument('--num-samples', type=int, default=100,
                        help='number of training samples (default: 100)')
    parser.add_argument('--noise-level', type=float, default=0.1,
                        help='noise level (default: 0.1)')
    parser.add_argument('--training-data-range', type=float, default=10,
                        help='range of the training data (default: 10)')
    parser.add_argument('--num-figures', type=int, default=2, choices=(1, 2, 3),
                        help='number of subplots to show (default: 2)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed (default: 0)')
    parser.add_argument('--output', type=str, default=None,
                        help='save the figure to this path instead of showing it')
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    fig = benchmark(
        num_samples=args.num_samples,
        noise_level=args.noise_level,
        training_data_range=args.training_data_range,
        num_figures=args.num_figures,
        seed=args.seed,
    )

    if args.output is not None:
        fig.savefig(args.output)
    else:
        plt.show()


if __name__ == '__main__':
    main()
