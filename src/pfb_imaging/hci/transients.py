"""Build separable time and frequency profiles for simulated transient sources."""

import numpy as np
import xarray as xr
import yaml


def generate_time_profile(times, peak_time, duration, shape):
    """Return the amplitude of a unit pulse at each sample time.

    Args:
        times: Seconds since the start of the observation.
        peak_time: Peak or onset time in seconds.
        duration: Gaussian standard deviation, decay time or step width in seconds.
        shape: One of ``gaussian``, ``exponential`` or ``step``.

    Raises:
        ValueError: The pulse shape is unknown.
    """
    t0 = peak_time

    if shape == "gaussian":
        sigma = duration
        profile = np.exp(-((times - t0) ** 2) / (2 * sigma**2))
    elif shape == "exponential":
        tau = duration
        profile = np.where(times >= t0, np.exp(-(times - t0) / tau), 0.0)

    elif shape == "step":
        delta_t = duration
        profile = np.where((times >= t0) & (times <= t0 + delta_t), 1.0, 0.0)

    else:
        raise ValueError(f"Unknown time profile shape: {shape}")

    return profile


def generate_frequency_profile(freqs, peak_flux, reference_freq, spectral_index):
    """Return a power-law spectrum at the requested frequencies.

    Args:
        freqs: Channel frequencies in Hz.
        peak_flux: Peak flux density at the reference frequency.
        reference_freq: Reference frequency in Hz.
        spectral_index: Exponent of the frequency ratio.
    """
    return peak_flux * (freqs / reference_freq) ** spectral_index


def generate_transient_spectra(times, freqs, transient_params):
    """Generate separable profiles for a single transient.

    Args:
        times: Ordered observation times in seconds.
        freqs: Channel frequencies in Hz.
        transient_params: YAML entry with time, frequency and optional
            periodicity settings. Pulse times are relative to the first sample.

    Returns:
        A time vector and a frequency vector whose outer product gives the
        dynamic spectrum.
    """
    # Extract parameters
    time_params = transient_params["time"]
    freq_params = transient_params["frequency"]
    periodicity = transient_params.get("periodicity", {"enabled": False})

    # since peak_time is set from start of observation
    times = times - times[0]

    # Generate base time profile
    time_profile = generate_time_profile(times, time_params["peak_time"], time_params["duration"], time_params["shape"])

    # Add periodicity if enabled
    if periodicity.get("enabled", False):
        period = periodicity["period"]
        total_duration = periodicity.get("total_duration", times[-1] - times[0])

        # Create periodic version by summing shifted copies
        periodic_profile = np.zeros_like(times)
        t_start = time_params["peak_time"]

        # Calculate how many periods fit in the total duration
        n_periods = int((total_duration - t_start) / period) + 1

        for n in range(n_periods):
            t_shift = n * period
            if t_start + t_shift <= total_duration:
                shifted_profile = generate_time_profile(
                    times, time_params["peak_time"] + t_shift, time_params["duration"], time_params["shape"]
                )
                periodic_profile += shifted_profile

        time_profile = periodic_profile

    # Generate frequency profile
    freq_profile = generate_frequency_profile(
        freqs, freq_params["peak_flux"], freq_params["reference_freq"], freq_params["spectral_index"]
    )

    return time_profile, freq_profile


def write_transient_spectra(inject_transients: str, all_times: np.ndarray, all_freqs: np.ndarray) -> None:
    """Compute transient time/frequency profiles over the full domain and write them to zarr.

    Args:
        inject_transients: Path to the transients YAML; output goes to ``<stem>.zarr``.
        all_times: Sorted unique times of the full domain.
        all_freqs: Sorted unique frequencies of the full domain.
    """
    with open(inject_transients, "r") as f:
        config = yaml.safe_load(f)
    transients = config["transients"]
    coords = {
        "TIME": (("TIME",), all_times),
        "FREQ": (("FREQ",), all_freqs),
    }
    names = []
    ras = []
    decs = []
    transient_ds = xr.Dataset(coords=coords)
    for transient in transients:
        tprofile, fprofile = generate_transient_spectra(all_times, all_freqs, transient)
        name = transient["name"]
        transient_ds[f"{name}_time_profile"] = (("TIME",), tprofile)
        transient_ds[f"{name}_freq_profile"] = (("FREQ",), fprofile)
        names.append(name)
        ras.append(transient["position"]["ra"])
        decs.append(transient["position"]["dec"])
    transient_ds = transient_ds.assign_attrs({"names": names, "ras": ras, "decs": decs})
    transient_baseoname = inject_transients.removesuffix("yaml")
    transient_ds.to_zarr(f"{transient_baseoname}zarr", mode="a")
