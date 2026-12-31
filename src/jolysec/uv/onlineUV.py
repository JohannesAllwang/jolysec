from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib
from datetime import datetime, timedelta
from dateutil import parser as dateutil_parser

from jolysec.Measurement import Measurement
from jolysec import os_utility as osu
from jolysec.samples.bioMOLECULE import bioMOLECULE, load_ac6

ac6 = load_ac6()

@dataclass
class onlineUV(Measurement):

    instrument: str = 'no instrument'
    path: str = '/home/johannes/pCloudDrive/jophd/rawdata/onlineUV/20221117/'
    spec_filename: str = '20221117_AC6_0_1_34ul_c01_000001.spc'
    name: str = 'unnamed'
    short_name: str = 'unnamed'
    color: str = None
    marker: str = None
    linestyle: str = ''
    shift: float = 1
    maxtime: float = 1000000
    mintime: float = 0
    refwl: float=280
    outwl: float=280
    alignment_time: float=280
    ellution_path: str="ellution"
    sample: bioMOLECULE = field(default_factory=lambda: ac6)

    def __post_init__(self):
        # Example: "20221117_AC6_0_1_34ul_c01_000001.spc"
        self.name = self.spec_filename.split(".spc")[0]
        self.filename = f"{self.name}_onlineUV.dat"
        osu.create_path(self.ellution_path)

    def get_log_filepath(self, spec_filename=None):
        if spec_filename is None:
            spec_filename = self.spec_filename
        log_filename = f'{spec_filename.split(".spc")[0]}.log'
        return Path(self.path) / log_filename

    def load_log(self, spec_filename=None):
        """
        Load J&M UV log file.
        Returns
        -------
        data : pd.DataFrame
            Columns:
                time       : elapsed time [s]
                datetime       : absolute timestamp
                Abs columns
        metadata : dict
            Header information
        """
        log_filepath = self.get_log_filepath(spec_filename)
        metadata = {}
        data_lines = []
        in_data = False
        with open(log_filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line == "[Data]":
                    in_data = True
                    continue
                if not in_data:
                    if "\t" in line:
                        key, value = line.split("\t", 1)
                        metadata[key] = value
                else:
                    data_lines.append(line)
        start_time = None
        if "Date" in metadata:
            # was: datetime.strptime(metadata["Date"], "%I:%M:%S.%f %p %m/%d/%Y")
            # -> broke under non-English LC_TIME (e.g. zh_TW) because %p only
            #    matches the locale's own AM/PM strings, not literal "AM"/"PM".
            start_time = dateutil_parser.parse(metadata["Date"])
        rows = []
        for line in data_lines:
            parts = line.split()
            if len(parts) < 2:
                continue
            t = datetime.strptime(
                parts[0],
                "%H:%M:%S.%f"
            )
            elapsed = (
                t.hour * 3600
                + t.minute * 60
                + t.second
                + t.microsecond / 1e6
            )
            values = [float(x) for x in parts[1:]]
            rows.append(
                [elapsed] + values
            )
        data = pd.DataFrame(rows)
        data.rename(
            columns={0: "time"},
            inplace=True
        )
        if start_time is not None:
            data["datetime"] = [
                start_time + timedelta(seconds=t)
                for t in data.time
            ]
        else:
            data["datetime"] = pd.NaT
        return data, metadata


    def get_time(self, spec_filename=None):
        """
        Return elapsed UV acquisition time [s].
        """
        data, _ = self.load_log(spec_filename)
        return data["time"].values

    def get_datetime(self, spec_filename=None):
        """
        Return elapsed UV acquisition time [s].
        """
        data, _ = self.load_log(spec_filename)
        return data["datetime"].values

    def get_spec_filename(self):
        return Path(self.path) / self.spec_filename

    def get_filename(self):
        return Path(self.ellution_path) / self.filename

    def get_data(self):
        """Convert .spc → .dat, then read the data."""
        import jolysec.uv.spc as spc
        spc_file = spc.File(self.get_spec_filename())
        spc_file.write_file(self.get_filename())
        return self.load_data()

    def load_data(self):
        """Load the whitespace-delimited .dat file as a DataFrame."""
        # Read one line to count columns correctly
        with open(self.get_filename(), "r") as f:
            first_line = f.readline()
            n_cols = len(first_line.split())
        colnames = ["wl"] + [f"Abs{i}" for i in range(n_cols - 1)]
        df = pd.read_csv(
            self.get_filename(),
            sep=r"\s+",
            names=colnames,
            engine="python",
        )
        return df

    def _table(self, mintime=None, maxtime=None):
        """
        Read log and spectra once. Returns time,
        datetime, wavelengths, matrix[wl, t].
        """
        if not self.get_filename().exists():
            self.get_data()                      # convert .spc on first use
        df = self.load_data()
        log, _ = self.load_log()
        wl = df.wl.to_numpy(float)
        matrix = df.drop(columns="wl").to_numpy(float)
        if matrix.shape[1] != len(log):
            raise ValueError(f"{matrix.shape[1]} spectra but {len(log)} log times")
        mintime = self.mintime if mintime is None else mintime
        maxtime = self.maxtime if maxtime is None else maxtime
        keep = ((log.time > mintime) & (log.time < maxtime)).to_numpy()
        return log.time.to_numpy()[keep], log.datetime.to_numpy()[keep], wl, matrix[:, keep]

    def get_Abs_wl(self, wl=280, first_index=20):
        time, datetime, wls, matrix = self._table()
        wls, matrix = wls[first_index:], matrix[first_index:]
        out = pd.DataFrame({"time": time, "datetime": datetime})
        for w in np.atleast_1d(wl):
            i = np.argmin(np.abs(wls - w))
            out[f"Abs{round(wls[i])}"] = matrix[i]
        return out

    def get_scaled_Abs(self, refwl=None, outwl=None, alignment_time=None):
        refwl = self.refwl if refwl is None else refwl
        outwl = np.atleast_1d(self.outwl if outwl is None else outwl)
        t_al = self.alignment_time if alignment_time is None else alignment_time
        ref_df = self.get_Abs_wl(refwl)
        time, ref = ref_df.time.to_numpy(), ref_df.iloc[:, 2].to_numpy()
        if not time.min() <= t_al <= time.max():
            raise ValueError(f"alignment_time {t_al} s is outside the data range")
        scaled, factors = [], []
        for w in outwl:
            y = self.get_Abs_wl(w).iloc[:, 2].to_numpy()
            at_t = np.interp(t_al, time, y)
            if np.isclose(at_t, 0):
                raise ValueError(f"Cannot scale {w} nm: zero absorbance at {t_al} s")
            factors.append(np.interp(t_al, time, ref) / at_t)
            scaled.append(y * factors[-1])
        stack = np.vstack(scaled)
        # one wavelength gives no spread: NaN, not 0 (0 breaks weighted fits)
        err = stack.std(axis=0, ddof=1) if len(stack) > 1 else np.full(len(time), np.nan)
        out = pd.DataFrame({"time": time, "datetime": ref_df.datetime,
                            "Abs": stack.mean(axis=0), "err_Abs": err})
        out.attrs.update(refwl_requested=refwl, refwl_used=int(ref_df.columns[2][3:]),
                         outwl=outwl.tolist(), scale_factors=factors,
                         mean_scale_factor=float(np.mean(factors)), alignment_time=t_al)
        return out

    def get_sigma(self, wl=280, mintime=0, maxtime=100, first_index=20,
                  detrend=True):
        """
        Estimate wavelength-dependent UV noise from a baseline time window.
        Parameters
        ----------
        wl : scalar or array-like
            Requested wavelengths [nm]. Each is matched to the nearest
            available wavelength, just as in get_Abs_wl().
        mintime, maxtime : float
            Time interval [s] used for estimating the noise.
        first_index : int
            Skip the first wavelength rows, consistent with get_Abs_wl().
        detrend : bool
            Remove a linear time trend before estimating the noise.
        Returns
        -------
        pd.Series
            Robust standard-deviation estimate for each wavelength,
            indexed by column names such as 'Abs280'.
        """
        time, _, wls, matrix = self._table(
            mintime=mintime, maxtime=maxtime
        )
        wls = wls[first_index:]
        matrix = matrix[first_index:, :]
        if len(time) < 3:
            raise ValueError(
                f"Only {len(time)} UV spectra between {mintime} and "
                f"{maxtime} s; need at least 3."
            )
        sigmas = {}
        for requested_wl in np.atleast_1d(wl):
            i = np.argmin(np.abs(wls - requested_wl))
            y = matrix[i].astype(float)
            valid = np.isfinite(time) & np.isfinite(y)
            t, y = time[valid], y[valid]
            if len(y) < 3:
                sigma = np.nan
            else:
                if detrend:
                    # Remove slow linear drift without removing fluctuations.
                    tc = t - np.mean(t)
                    slope, intercept = np.polyfit(tc, y, 1)
                    y = y - (slope * tc + intercept)
                residual = y - np.median(y)
                mad = np.median(np.abs(residual))
                sigma = 1.4826 * mad
            sigmas[f"Abs{round(wls[i])}"] = sigma
        return pd.Series(sigmas, dtype=float, name="sigma")

    def get_wavelength_map(self, wl_min=210, wl_max=900):
        time, _, wls, m = self._table()
        data = {"time": time}
        for w, row in zip(wls[1:], m[1:]):       # skips row 0, as your version did
            if wl_min <= w <= wl_max:
                data[f"A{w:.0f}"] = row
        return pd.DataFrame(data)

    def plot_spectral_ratio(self, time_min=None, time_max=None, ax=None,
                            cmap="viridis"):
        df = self.get_wavelength_map()
        if time_min is not None:
            df = df[df["time"] >= time_min]
        if time_max is not None:
            df = df[df["time"] <= time_max]
        wavelengths = np.array([
            float(col[1:]) for col in df.columns if col.startswith("A")
        ])
        wavelengths = np.sort(wavelengths)
        ratio = df[[f"A{wl:.0f}" for wl in wavelengths]].div(
            df["A280"], axis=0
        )
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()
        norm = plt.Normalize(df["time"].min(), df["time"].max())
        cmap_obj = matplotlib.colormaps[cmap]
        for (_, row), (_, spectrum) in zip(
            df.iterrows(),
            ratio.iterrows()
        ):
            ax.plot(
                wavelengths,
                spectrum.values,
                color=cmap_obj(norm(row["time"]))
            )
        sm = cm.ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax)
        cbar.set_label("Time [s]")
        ax.set_xlabel("Wavelength [nm]")
        ax.set_ylabel(r"$A(\lambda) / A_{280}$")
        return fig, ax

    def plot_full_wavelength_map(self,
                              wl_min=210,
                              wl_max=900,
                              refwl=None,
                                 ax=None,
                              alignment_time=None,
                              cmap="plasma",
                              show=True):
        """
        Plot full wavelength-resolved absorbance map (time vs wavelength).
        Uses reference wavelength scaling similar to get_scaled_Abs.
        """
        if refwl is None:
            refwl = self.refwl
        if alignment_time is None:
            alignment_time = self.alignment_time
        df = self.load_data().T
        wavelengths = []
        absorbance_matrix = []
        time_axis = None
        ref_trace = None
        ref_idx = None
        # --- collect data ---
        for i in range(20, 151):
            wl = int(df.iat[0, i])
            if wl < wl_min or wl > wl_max:
                continue
            Abs = df[i][1:].astype(float).values
            time = self.get_time()
            # store reference
            if np.isclose(wl, refwl, atol=0.5):
                ref_trace = Abs.copy()
                ref_time = time.copy()
                ref_idx = np.argmin(np.abs(ref_time - alignment_time))
            wavelengths.append(wl)
            absorbance_matrix.append(Abs)
            if time_axis is None:
                time_axis = time
        wavelengths = np.array(wavelengths)
        absorbance_matrix = np.array(absorbance_matrix)
        # --- scaling using reference wavelength ---
        if ref_trace is None:
            raise ValueError("Reference wavelength not found.")
        ref_value = ref_trace[ref_idx]
        scaled_matrix = np.zeros_like(absorbance_matrix)
        for j in range(len(wavelengths)):
            wl_trace = absorbance_matrix[j]
            factor = ref_value / (wl_trace[ref_idx] + 1e-12)
            scaled_matrix[j] = wl_trace * factor
        # --- plot ---
        if show:
            if ax is None:
                fig, ax = plt.subplots(figsize=(4,2))
            else:
                ax=ax
                fig = ax.get_figure()
            extent = [
                time_axis[0],
                time_axis[-1],
                wavelengths.min(),
                wavelengths.max()
            ]
            # sort by wavelength for nicer gradient
            sort_idx = np.argsort(wavelengths)
            wavelengths_sorted = wavelengths[sort_idx]
            matrix_sorted = scaled_matrix[sort_idx]
            # colors = plu.cm_for_l('plasma', wavelengths)
            norm = plt.Normalize(wl_min, wl_max)
            comap = matplotlib.colormaps[cmap]
            for wl, absorbance in zip(wavelengths_sorted, matrix_sorted):
                color = comap(norm(wl))
                ax.plot(time_axis, absorbance, color=color)
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("Abs [A.U.]")
            # cbar = plt.colorbar(im, ax=ax)
            # cbar.set_label("Scaled Absorbance")
            sm = cm.ScalarMappable(norm=norm, cmap=comap)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            cbar.set_label("Wavelength (nm)")
        return {
            "time": time_axis,
            "wavelengths": wavelengths,
            "abs_matrix": scaled_matrix
        }

    def to_concentration(self, biomolecule=None, wl=280, pathlength_cm=1.0):
        """Unscaled A(wl) -> mol/L (cmol) and g/L (c)."""
        if biomolecule is None:
            biomolecule = self.sample
        df = self.get_Abs_wl(wl)
        used = int(df.columns[2][3:])
        df = df.rename(columns={df.columns[2]: "Abs"})
        df["cmol"] = df.Abs / (biomolecule.get_epsilon(used) * pathlength_cm)
        df["c"] = df.cmol * biomolecule.get_Mw()
        return df

    def to_I0(self, biomolecule=None, wl=280, pathlength_cm=1.0):
        if biomolecule is None:
            biomolecule = self.sample
        df = self.to_concentration(biomolecule, wl, pathlength_cm)
        df["pseudoI0"] = df.c / biomolecule.get_I0_prefactor()   # check: / or * ?
        return df

    def _uv_map(self, wl_min, wl_max, time_min=None, time_max=None):
        """time, wavelengths (sorted), matrix[wavelength, time]."""
        df = self.get_wavelength_map(wl_min, wl_max)
        lo = self.mintime if time_min is None else time_min
        hi = self.maxtime if time_max is None else time_max
        df = df[(df.time >= lo) & (df.time <= hi)]
        cols = sorted((c for c in df.columns if c != "time"),
                      key=lambda c: float(c[1:]))
        if df.empty or not cols:
            raise ValueError("No data in the requested time/wavelength range.")
        wl = np.array([float(c[1:]) for c in cols])
        return df.time.to_numpy(), wl, df[cols].to_numpy().T

    @staticmethod
    def _add_lines(fig, x, ys, values, cmap, bar_title, row, col):
        """Lines colored by `values`, plus a matching colorbar."""
        import plotly.graph_objects as go
        from plotly.colors import sample_colorscale
        vmin, vmax = float(np.min(values)), float(np.max(values))
        pos = (np.asarray(values) - vmin) / ((vmax - vmin) or 1)
        for y, v, color in zip(ys, values, sample_colorscale(cmap, list(pos))):
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="lines", line=dict(color=color, width=1),
                showlegend=False,
                hovertemplate=f"{bar_title}: {v:.0f}<br>%{{x}}, %{{y:.3g}}<extra></extra>"),
                row=row, col=col)
        # invisible trace that only carries the colorbar
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", showlegend=False,
            hoverinfo="skip",
            marker=dict(colorscale=cmap, cmin=vmin, cmax=vmax, color=[vmin],
                        showscale=True, colorbar=dict(title=bar_title))),
            row=row, col=col)

    def plotly_Abs(self, wl=280, fig=None, row=None, col=None):
        """Chromatogram(s) at one or several wavelengths."""
        import plotly.graph_objects as go
        df = self.get_Abs_wl(wl)
        fig = go.Figure() if fig is None else fig
        for c in df.columns.drop(["time", "datetime"]):
            fig.add_trace(go.Scatter(x=df.time, y=df[c], mode="lines",
                                     name=f"{c[3:]} nm"), row=row, col=col)
        fig.update_xaxes(title_text="Time [s]", row=row, col=col)
        fig.update_yaxes(title_text="Abs [a.u.]", row=row, col=col)
        return fig

    def plotly_scaled_Abs(self, fig=None, row=None, col=None, **kwargs):
        import plotly.graph_objects as go
        df = self.get_scaled_Abs(**kwargs)
        fig = go.Figure() if fig is None else fig
        fig.add_trace(go.Scatter(
            x=df.time, y=df.Abs, mode="lines", name=self.short_name,
            line=dict(color=None),
            error_y=dict(type="data", array=df.err_Abs, width=0, thickness=0.5)),
            row=row, col=col)
        fig.add_vline(x=df.attrs["alignment_time"], line_dash="dot",
                      row=row, col=col)
        fig.update_xaxes(title_text="Time [s]", row=row, col=col)
        fig.update_yaxes(title_text=f"Abs scaled to {df.attrs['refwl_used']} nm",
                         row=row, col=col)
        return fig

    def plotly_spectral_ratio(self, time_min=None, time_max=None, refwl=None,
                              wl_min=210, wl_max=900, cmap="Viridis",
                              max_traces=150, fig=None, row=None, col=None):
        import plotly.graph_objects as go
        refwl = self.refwl if refwl is None else refwl
        time, wl, m = self._uv_map(wl_min, wl_max, time_min, time_max)
        i = np.argmin(np.abs(wl - refwl))
        step = max(1, int(np.ceil(len(time) / max_traces)))
        m, time = m[:, ::step], time[::step]
        ref = np.where(np.isclose(m[i], 0), np.nan, m[i])
        fig = go.Figure() if fig is None else fig
        self._add_lines(fig, wl, (m / ref).T, time, cmap, "Time [s]", row, col)
        fig.update_xaxes(title_text="Wavelength [nm]", row=row, col=col)
        fig.update_yaxes(title_text=f"A(λ) / A{wl[i]:.0f}", row=row, col=col)
        return fig

    def plotly_full_wavelength_map(self, wl_min=210, wl_max=900, refwl=None,
                                   alignment_time=None, cmap="Plasma",
                                   max_traces=150, fig=None, row=None, col=None):
        import plotly.graph_objects as go
        refwl = self.refwl if refwl is None else refwl
        t_al = self.alignment_time if alignment_time is None else alignment_time
        time, wl, m = self._uv_map(wl_min, wl_max)
        i = np.argmin(np.abs(wl - refwl))
        k = np.argmin(np.abs(time - t_al))
        at_t = np.where(np.isclose(m[:, k], 0), np.nan, m[:, k])
        scaled = m * (m[i, k] / at_t)[:, None]
        step = max(1, int(np.ceil(len(wl) / max_traces)))
        fig = go.Figure() if fig is None else fig
        self._add_lines(fig, time, scaled[::step], wl[::step], cmap,
                        "Wavelength [nm]", row, col)
        fig.update_xaxes(title_text="Time [s]", row=row, col=col)
        fig.update_yaxes(title_text="Abs [a.u.]", row=row, col=col)
        return fig
