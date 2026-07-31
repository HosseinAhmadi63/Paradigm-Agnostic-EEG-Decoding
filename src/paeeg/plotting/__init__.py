from .figures import (
    plot_common_heatmaps,
    plot_corrected_accuracy,
    plot_epoch_rejection,
    plot_method_ranks,
    plot_paired_differences,
    plot_principal_distributions,
    plot_specific_methods,
    plot_topomap_examples,
)

__all__ = [name for name in globals() if name.startswith("plot_")]
