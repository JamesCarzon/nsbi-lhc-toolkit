# Archived examples

Examples that are no longer maintained, kept for reference. They are not run by any pipeline and may
not work against the current `nsbi_common_utils`.

- [`gaussian_location/`](gaussian_location/): closed-form Gaussian location-scale construction study
  (no Minuit/JAX/NSBI pipeline).
- [`gaussian_mixture/`](gaussian_mixture/): 2D Gaussian mixture NSBI pipeline, the predecessor of
  [`examples/gaussian_mixture_spike_slab/`](../examples/gaussian_mixture_spike_slab/), which still
  links here for shared background.

The `run_*.sh` scripts in `gaussian_mixture/` `cd` into the example's old location
(`examples/gaussian_mixture`) and will fail as-is.
