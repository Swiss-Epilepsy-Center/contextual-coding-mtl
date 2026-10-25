import re 
import os
import pickle
import scipy.io
import numpy as np 
import pandas as pd 
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional, Tuple, Union, Dict

import utils.neuralynx_io as nl
from utils.utils import pad_array
from utils.analysis import compute_isi, compute_waveform_metrics


REGION_MAP = {
    'E': 0, 'EC': 0,
    'A': 1,
    'AH': 2,
    'P': 3, 'PH': 3
}

SIDE_MAP = {
    'L': 0,
    'R': 1
}

REVERSE_REGION_MAP = {
    0: 'EC',
    1: 'AMG',
    2: 'aHC',
    3: 'pHC'
}

REVERSE_SIDE_MAP = {
    0: 'L',
    1: 'R'
}


def encode_electrode_region(electrode_name: str) -> Tuple[int, int]:
    """
    Encode an electrode name (e.g., 'EC1L') into region and side indices.

    Args:
        electrode_name: Electrode label as string.

    Returns:
        A tuple (region, side) as integers.

    Raises:
        ValueError: If the electrode name is invalid.
    """
    cleaned = re.sub(r'\d+', '', electrode_name).strip().upper()
    region_key = cleaned[:-1]
    side_key = cleaned[-1]

    region = REGION_MAP.get(region_key)
    side = SIDE_MAP.get(side_key)

    if region is None or side is None:
        raise ValueError(f"Invalid electrode name: {electrode_name}")

    return region, side


def decode_electrode_region(region: int, side: int) -> str:
    """
    Decode region and side into an electrode label string.

    Args:
        region: Region index.
        side: Side index.

    Returns:
        Electrode label (e.g., "Amyg, L").

    Raises:
        ValueError: If indices are not valid.
    """
    region_str = REVERSE_REGION_MAP.get(region)
    side_str = REVERSE_SIDE_MAP.get(side)

    if region_str is None or side_str is None:
        raise ValueError(f"Invalid region ({region}) or side ({side})")

    return f"{region_str}, {side_str}"


class Spike:
    """
    Represents a single neural spike event.

    Attributes:
        channel_number (int): Electrode channel number.
        time_step (float): Timestamp of the spike in milliseconds.
        cluster_number (int): Cluster ID to which the spike belongs.
    """
    def __init__(self, channel_number: int, time_step: float, cluster_number: int):
        self.channel_number = int(channel_number)
        self.time_step = float(time_step)
        self.cluster_number = int(cluster_number)

    def __str__(self) -> str:
        return f"Spike: Channel {self.channel_number}, Time (ms) {self.time_step}, Cluster {self.cluster_number}"


class SpikeArray:
    """
    Container for a collection of Spike objects.

    Methods:
        get_data(): Returns raw spike data as an ndarray.
        get_clustered_data(): Groups spikes by cluster and channel.
        read_from_file(): Loads spike and waveform data from .MAT files.
    """
    def __init__(self, spike_data: Optional[Union[np.ndarray, List[Spike]]] = None):
        if isinstance(spike_data, np.ndarray):
            self.spikes: List[Spike] = [Spike(*spike_info) for spike_info in spike_data]
        else:
            self.spikes = spike_data if spike_data is not None else []

    def __str__(self) -> str:
        return f"Spike data:\n" + "\n".join(str(spike) for spike in self.spikes)

    def get_data(self) -> np.ndarray:
        """
        Return spike data as a NumPy array.

        Returns:
            Array of shape (N, 3): [channel_number, time_step, cluster_number]
        """
        return np.array([
            [spike.channel_number, spike.time_step, spike.cluster_number]
            for spike in self.spikes
        ], dtype=float)

    def get_clustered_data(self) -> Tuple[np.ndarray, List[List[float]]]:
        """
        Get clustered spikes by channel and cluster number.

        Returns:
            A tuple of:
            - Array of shape (N, 2): each row is [channel, cluster]
            - List of spike times for each cluster
        """
        spikes_arr = self.get_data()
        spike_cat = []
        spike_T = []

        for channel in np.unique(spikes_arr[:, 0]):
            for cluster in np.unique(spikes_arr[spikes_arr[:, 0] == channel, 2]):
                cluster_spikes = spikes_arr[(spikes_arr[:, 0] == channel) & (spikes_arr[:, 2] == cluster), 1]
                spike_cat.append([channel, cluster])
                spike_T.append(cluster_spikes.tolist())

        return np.array(spike_cat), spike_T

    @classmethod
    def read_from_file(cls, data_root: str, files: List[str]) -> Tuple['SpikeArray', np.ndarray]:
        """
        Load spikes and waveforms from .mat files.

        Args:
            data_root: Directory path to the files.
            files: List of filenames to load.

        Returns:
            A SpikeArray and an array of waveforms.
        """
        all_spikes = []
        all_waveforms = []

        for el_num, file in enumerate(files):
            mat_data = scipy.io.loadmat(os.path.join(data_root, file))
            cluster_class = mat_data['cluster_class']
            valid_inds = cluster_class[:, 0] != 0

            # Prepare spike data
            spikes = cluster_class[valid_inds]
            spike_array = np.column_stack((
                np.full(len(spikes), el_num),
                spikes[:, 1],
                spikes[:, 0]
            ))
            all_spikes.append(spike_array)

            # Prepare waveform data
            waveforms = mat_data['spikes'][valid_inds]
            waveform_data = np.column_stack((
                np.full(len(waveforms), el_num),
                cluster_class[valid_inds, 0],
                waveforms
            ))
            all_waveforms.append(waveform_data)

        combined_spikes = np.vstack(all_spikes)
        combined_waveforms = np.vstack(all_waveforms)
        return cls(combined_spikes), combined_waveforms


class Event:
    """
    Represents a trigger event.

    Attributes:
        time_start (float): Start time of the event (ms).
        time_end (float): End time of the event (ms).
        category (int): Category label (e.g., 0 = Landscape, 1 = Face).
    """
    def __init__(self, time_start: float, time_end: float, category: int):
        self.time_start = float(time_start)
        self.time_end = float(time_end)
        self.category = int(category)

        if self.category == 0:
            self.time_start -= 2000
            self.time_end += 2000

    def __str__(self) -> str:
        return f"Event: Time Step {self.time_start}, Category {self.category}"


class EventArray:
    """
    Container for a collection of Event objects.

    Methods:
        get_data(): Returns event data as an ndarray.
        get_category_timesteps(): Gets time intervals for a specific category.
        get_categories(): Returns unique event categories.
        read_from_file(): Loads events from .NEV files and applies preprocessing.
    """
    def __init__(self, event_data: Optional[Union[np.ndarray, List[Event]]] = None):
        if isinstance(event_data, np.ndarray):
            self.events: List[Event] = [Event(*event_info) for event_info in event_data]
        else:
            self.events = [] if event_data is None else event_data

    def __str__(self) -> str:
        return '\n'.join(str(event) for event in self.events)

    def __iter__(self):
        self._index = 0
        return self

    def __next__(self) -> Event:
        if self._index < len(self.events):
            event = self.events[self._index]
            self._index += 1
            return event
        raise StopIteration

    def __len__(self) -> int:
        return len(self.events)

    def add_event(self, event: Event) -> None:
        self.events.append(event)

    def get_data(self) -> np.ndarray:
        """
        Returns:
            Event data as (N, 3) array: [start_time, end_time, category]
        """
        return np.array([[e.time_start, e.time_end, e.category] for e in self.events], dtype=float)

    def get_category_timesteps(self, category: int) -> np.ndarray:
        """
        Filter events by category and return start/end times.

        Args:
            category: Integer category label.

        Returns:
            Array of [start_time, end_time] for matching events.
        """
        full_events = self.get_data()
        return full_events[full_events[:, 2] == category, 0:2]

    def get_categories(self) -> np.ndarray:
        """
        Returns:
            Unique category values across events.
        """
        return np.unique(self.get_data()[:, 2]).astype(int)

    @classmethod
    def read_from_file(cls, file_path: Union[str, Path], duration: int = 23800) -> 'EventArray':
        """
        Load event data from a .nev file.

        Args:
            file_path: Path to the Neuralynx NEV file.
            duration: Duration (in ms) to apply to events.

        Returns:
            EventArray object.
        """
        nev = nl.load_nev(file_path)

        all_events = np.column_stack((
            nev["events"]["ttl"],
            nev["events"]["TimeStamp"]
        ))

        # Isolate only the relevant trial section
        all_events = all_events[np.where(all_events[:, 0] == 63)[0][0]:, :]
        all_events = all_events[:np.where(all_events[:, 0] == 63)[0][-1] + 4, :]

        event_list = all_events[
            (all_events[:, 0] > 0) & (all_events[:, 0] <= 17), 1
        ]

        # Remove artifacts (close successive TTL pulses)
        inter_event_diff = np.diff(event_list)
        too_close = np.where(inter_event_diff < 0.5 * np.median(inter_event_diff))[0]
        event_list = np.delete(event_list, 1 + too_close)

        # Assign categories
        event_cat = np.zeros(len(event_list))
        event_cat[1::2] = 1  # even indices = 0 (landscape), odd = 1 (faces)

        event_data = np.column_stack((event_list / 1000, event_list / 1000 + duration, event_cat))
        return cls(event_data)
    

class NeuronDataset:
    """
    Container for spike and event data per neuron. Builds a structured DataFrame
    mapping spike times to stimulus events.

    Attributes:
        spike_T (List[List[float]]): List of spike times per neuron.
        spike_cat (np.ndarray): Array of [channel, cluster] labels.
        events (EventArray): Associated experimental events.
        el_names (List[str]): Electrode names corresponding to each channel.
        recording_num (int): Index of the recording session.
        event_spike_df (pd.DataFrame): Main spike-event DataFrame.
    """
    def __init__(
        self,
        spike_T: List[List[float]],
        spike_cat: np.ndarray,
        events: EventArray,
        el_names: List[str],
        recording_num: Union[int, List[int]] = 0,
        event_spike_df: Optional[pd.DataFrame] = None
    ) -> None:
        self.spike_T = spike_T
        self.spike_cat = spike_cat
        self.events = events
        self.recording_num = recording_num
        self.el_names = el_names
        self.event_spike_df = self._create_event_spike_df(event_spike_df)

    def _create_event_spike_df(
        self,
        existing_df: Optional[pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Generate a spike-event DataFrame if one is not already provided.

        Args:
            existing_df: Optional precomputed DataFrame.

        Returns:
            DataFrame mapping spikes to experimental events.
        """
        if isinstance(existing_df, pd.DataFrame):
            return existing_df

        data = []
        for neuron_idx, ((electrode, cluster), spikes) in enumerate(zip(self.spike_cat, self.spike_T)):
            region = decode_electrode_region(*encode_electrode_region(self.el_names[int(electrode)]))
            for category in self.events.get_categories():
                for start, end in self.events.get_category_timesteps(category):
                    duration = end - start
                    event_idx = np.where(start == self.events.get_data()[:, 0])[0][0]
                    spike_times = np.array(spikes)[(spikes >= start) & (spikes <= end)] - start
                    data.append([
                        self.recording_num, neuron_idx, region, electrode, cluster,
                        category, event_idx, spike_times, int(duration)
                    ])

        return pd.DataFrame(data, columns=[
            "recording", "neuron", "region", "electrode", "cluster",
            "event_category", "event_num", "spike_times", "event_duration"
        ])
    
    def get_data(self) -> pd.DataFrame:
        """
        Returns:
            The spike-event DataFrame.
        """
        return self.event_spike_df


class Recordings:
    """
    Loader for handling multiple experimental recording sessions.

    Attributes:
        data_root (str): Root directory for dataset recordings.
        recording_folders (List[str]): Subdirectories for each recording.
        event_duration (int): Duration of each event in milliseconds.
    """
    def __init__(self, data_root: str, recording_folders: List[str], event_duration: int = 23850) -> None:
        self.data_root = data_root
        self.recording_folders = recording_folders
        self.event_duration = event_duration
        
    def load_data(
        self,
        recording_number: Union[int, str, List[int], np.ndarray],
        files: Optional[List[List[str]]] = None,
        event_array: Optional[List[np.ndarray]] = None
    ) -> Tuple:
        """
        Load spike/event data from one or more recordings.

        Args:
            recording_number: Recording index, list of indices, or "all".
            files: Optional list of files per recording.
            event_array: Optional list of event arrays per recording.

        Returns:
            Tuple of all data (spikes, waveforms, metadata, etc.).
        """
        if isinstance(recording_number, int):
            return self._load_single(recording_number, files, event_array)

        if isinstance(recording_number, str) and recording_number == "all":
            recording_number = list(range(len(self.recording_folders)))

        if isinstance(recording_number, (list, np.ndarray)):
            return self._load_multiple(recording_number, files, event_array)

    def _load_single(
        self,
        recording_number: int,
        file_cats: Optional[List[str]],
        event_array: Optional[np.ndarray]
    ) -> Tuple:
        files = self._filter_files(recording_number, file_cats)
        event_file = self._get_event_file(recording_number)
        el_names = [re.sub("[^A-Z0-9]", "", file) for file in files]
        events = self._load_events(event_file, event_array)
        spikes, waveforms = self._load_spikes(recording_number, files)
        spike_cat, spike_T = spikes.get_clustered_data()
        neuron_data = NeuronDataset(spike_T, spike_cat, events, el_names, recording_num=recording_number)
        return events, spikes, waveforms, spike_cat, spike_T, el_names, neuron_data

    def _load_multiple(
        self,
        recording_numbers: Union[List[int], np.ndarray],
        files: Optional[List[List[str]]],
        event_array: Optional[List[np.ndarray]]
    ) -> Tuple:
        all_data = {
            'events': [], 'spikes': [], 'waveforms': [],
            'spike_cat': [], 'spike_T': [], 'el_names': [],
        }
        full_df = []

        for i in recording_numbers:
            file_cat = files[i] if files else []
            event_arr = None if event_array is None else event_array[i]
            e, s, w, sc, st, en, nd = self._load_single(i, file_cat, event_arr)

            all_data['events'].append(e)
            all_data['spikes'].append(s)
            all_data['waveforms'].append(w)
            all_data['spike_cat'].append(sc)
            all_data['spike_T'].append(st)
            all_data['el_names'].append(en)
            full_df.append(nd.get_data())

        full_neuron_data = pd.concat(full_df, ignore_index=True)
        neuron_dataset = NeuronDataset(
                                all_data['spike_T'], 
                                all_data['spike_cat'],
                                all_data['events'], 
                                all_data['el_names'],
                                recording_num=recording_numbers,
                                event_spike_df=full_neuron_data
                            )

        return (*all_data.values(), neuron_dataset)
    
    def _get_folder_path(self, recording_number: int) -> str:
        return os.path.join(self.data_root, self.recording_folders[recording_number])

    def _filter_files(self, recording_number: int, file_cats: Optional[List[str]]) -> List[str]:
        folder_path = self._get_folder_path(recording_number)
        all_files = os.listdir(folder_path)
        if not file_cats:
            return [f for f in all_files if f.endswith(".mat")]
        return [f for f in all_files if any(fc in f for fc in file_cats)]

    def _get_event_file(self, recording_number: int) -> str:
        folder_path = self._get_folder_path(recording_number)
        return os.path.join(folder_path, next(f for f in os.listdir(folder_path) if f.endswith(".nev")))

    def _load_events(self, event_file: str, event_array: Optional[np.ndarray]) -> EventArray:
        return EventArray.read_from_file(event_file) if event_array is None else EventArray(event_array)

    def _load_spikes(self, recording_number: int, files: List[str]) -> Tuple[SpikeArray, np.ndarray]:
        folder_path = self._get_folder_path(recording_number)
        return SpikeArray.read_from_file(folder_path, files)


def get_X_Y(
    neuron_df: pd.DataFrame,
    events: List,
    trial_length: int,
    bin_width: int = 100
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[str]]:
    """
    Convert spike times into binned spike counts (X, Y matrices) for modeling.

    Args:
        neuron_df: DataFrame of neuron spike data.
        events: List of EventArray per recording.
        trial_length: Number of bins per trial.
        bin_width: Size of each bin in ms.

    Returns:
        X: Stimulus label per time bin.
        Y: Spike count per neuron and time bin.
        event_times: Timing of each bin.
        regions: Region label for each neuron.
    """
    spike_rates = {}
    all_labels = []
    regions = []
    event_times = []
    neuron_index = 0

    for recording_id in np.unique(neuron_df.recording):
        recording_data = neuron_df[neuron_df.recording == recording_id]

        for neuron_id in np.unique(recording_data.neuron):
            neuron_data = recording_data[recording_data.neuron == neuron_id].sort_values("event_num")

            neuron_counts = []
            neuron_labels = []
            tmp_event_times = []

            for _, row in neuron_data.iterrows():
                bin_edges = np.arange(0, row.event_duration + bin_width, bin_width)
                counts, _ = np.histogram(row.spike_times, bins=bin_edges)

                neuron_counts.extend(counts)
                neuron_labels.extend([row.event_category] * len(counts))

                event_start = events[recording_id].get_data()[row.event_num, 0]
                tmp_event_times.extend(bin_edges[:-1] + event_start)

            spike_rates[neuron_index] = pad_array(np.array(neuron_counts), trial_length, pad_value=np.nan)
            if neuron_index == 0:
                all_labels = pad_array(np.array(neuron_labels), trial_length, pad_value=0)

            regions.append(neuron_data.iloc[0].region)
            event_times.append(np.array(tmp_event_times))
            neuron_index += 1

    Y = np.array(list(spike_rates.values()))
    X = all_labels  

    return X, Y, event_times, regions


def read_patients_training_dataset(
    patients: List[str],
    data_root: str,
    bin_width: int,
    soz_path: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List, List, List, List, List, List, Optional[np.ndarray]]:
    """
    Load data from multiple patients and construct spike matrix.

    Args:
        patients: List of patient IDs.
        data_root: Root path to all patient folders.
        bin_width: Bin width for spike counts.
        soz_path: Optional path to SOZ info.

    Returns:
        Tuple of all data matrices and metadata.
    """
    soz_table = read_soz_table(soz_path) if soz_path else None

    X, Y = [], []
    regions, regions_patient = [], []
    all_waveforms, is_intervals, firing_rates, snr_values, peak_amplitudes, num_clusters_per_contact, is_soz_flags = [], [], [], [], [], [], []

    trial_length, total_duration = 0, 0

    for patient in tqdm(patients, desc="Loading patient data"):

        patient_results = process_single_patient(patient, data_root, bin_width, soz_table, total_duration, trial_length)

        if total_duration == 0:
            total_duration = patient_results['total_duration']
            trial_length = patient_results['trial_length']
            X = patient_results['X']

        Y.extend(patient_results['Y'])
        regions.extend(patient_results['regions'])
        regions_patient.extend([patient] * len(patient_results['regions']))

        all_waveforms.extend(patient_results['waveforms'])
        is_intervals.extend(patient_results['isi'])
        firing_rates.extend(patient_results['firing_rates'])
        snr_values.extend(patient_results['snr'])
        peak_amplitudes.extend(patient_results['peak_amplitudes'])
        num_clusters_per_contact.extend(patient_results['num_clusters_per_contact'])
        if soz_path:
            is_soz_flags.extend(patient_results['is_soz'])

    return (
        np.array(X).T,
        np.array(Y).T,
        np.array(regions),
        all_waveforms,
        is_intervals,
        firing_rates,
        snr_values,
        peak_amplitudes,
        num_clusters_per_contact, 
        np.array(is_soz_flags) if soz_path else None
    )


def process_single_patient(    
    patient: str,
    data_root: str,
    bin_width: int,
    soz_table: Optional[pd.DataFrame],
    total_duration: int,
    trial_length: int
) -> Dict:
    """
    Process data from a single patient.

    Args:
        patient: Patient ID.
        data_root: Base path for recordings.
        bin_width: Bin width in ms.
        soz_table: Table of SOZ annotations.
        total_duration: Initial total trial duration.
        trial_length: Initial trial length in bins.

    Returns:
        Dictionary of processed patient data.
    """
    patient_folders = [f for f in os.listdir(data_root) if patient in f]
    recordings = Recordings(data_root, patient_folders)

    events, spikes, waveforms, spike_cat, spike_T, el_names, neuron_data_obj = recordings.load_data("all")
    neuron_data = neuron_data_obj.get_data()

    if total_duration == 0:
        total_duration = neuron_data[(neuron_data.recording == 0) & (neuron_data.neuron == 0)].event_duration.sum()
        trial_length = neuron_data[(neuron_data.recording == 0) & (neuron_data.neuron == 0)].event_duration.sum() / bin_width

    isi, firing_rates, snr_values, peak_amplitudes, num_clusters_per_contact, is_soz_flags = [], [], [], [], [], []

    for rec_idx, recording in enumerate(spike_T):
        rec_waveforms = waveforms[rec_idx]
        clusters = np.unique(rec_waveforms[:, :2], axis=0)

        exp_start = events[rec_idx].get_data()[0, 0]
        exp_end = exp_start + total_duration

        for i, spikes_arr in enumerate(recording):
            valid_spikes = extract_valid_spikes(spikes_arr, exp_start, exp_end)

            isi.append(compute_isi(valid_spikes))
            firing_rates.append(len(valid_spikes) / (0.001 * (exp_end - exp_start)))

            snr, peak = compute_waveform_metrics(rec_waveforms, clusters[i], valid_spikes)
            snr_values.append(snr)
            peak_amplitudes.append(peak)

    for recording in waveforms:
        for el in np.unique(recording[:, 0]):
            num_clusters_per_contact.append(len(np.unique(recording[recording[:, 0] == el, 1])))

    if soz_table is not None:
        is_soz_flags = get_is_soz(neuron_data, el_names, patient, soz_table)

    X_patient, Y_patient, _, region = get_X_Y(neuron_data, events, trial_length, bin_width)

    return dict(
        X=X_patient,
        Y=Y_patient,
        regions=region,
        waveforms=waveforms,
        isi=isi,
        firing_rates=firing_rates,
        snr=snr_values,
        peak_amplitudes=peak_amplitudes,
        is_soz=is_soz_flags,
        num_clusters_per_contact=num_clusters_per_contact,
        total_duration=total_duration,
        trial_length=trial_length
    )


def read_soz_table(soz_path: str) -> pd.DataFrame:
    """Read seizure onset zone (SOZ) annotations from Excel."""
    soz = pd.read_excel(soz_path)
    return soz.fillna('')


def get_is_soz(
    neuron_df: pd.DataFrame,
    el_names: List[List[str]],
    patient: str,
    soz: pd.DataFrame
) -> List[bool]:
    """
    Assign SOZ flag to each neuron.

    Args:
        neuron_df: Spike-event DataFrame.
        el_names: Electrode names per recording.
        patient: Patient ID.
        soz: SOZ table with annotations.

    Returns:
        List of boolean flags for SOZ.
    """
    flags = []
    for r in range(len(el_names)):
        for el_i in range(len(el_names[r])):
            n_neurons = len(
                neuron_df[(neuron_df.recording == r) & (neuron_df.electrode == el_i)].cluster.unique()
            )
            patient_soz = soz[soz.Patient == patient].SOZ_electrodes.values[0]
            is_in_soz = el_names[r][el_i] in patient_soz.split(", ") if isinstance(patient_soz, str) else False
            flags.extend([is_in_soz] * n_neurons)
    return flags


def extract_valid_spikes(spikes: List[float], start: float, end: float) -> np.ndarray:
    """Filter spike times between start and end."""
    spikes = np.array(spikes)
    return spikes[(spikes >= start) & (spikes <= end)]


def read_frame_analysis(
    frame_analysis_path: str,
    events_sigma: int,
    bin_width: int,
    type: str = ''
) -> Tuple[np.ndarray, List[str]]:
    """
    Load and return precomputed frame analysis results.

    Args:
        frame_analysis_path: Directory where frame files are stored.
        events_sigma: Smoothing sigma used for filtering.
        bin_width: Width of bins used in analysis.
        type: Analysis type ('smooth', 'categ', or '')

    Returns:
        Tuple of analysis array and event names.
    """
    if type in ['smooth', 'categ']:
        filename = f"{type}_frames_analysis_sigma_{events_sigma}_binwidth_{bin_width}.pickle"
    else:
        filename = f"{type}frames_analysis_binwidth_{bin_width}.pickle"

    with open(os.path.join(frame_analysis_path, filename), 'rb') as f:
        frames_analysis = pickle.load(f)

    frames_analysis_array = np.array(list(frames_analysis.values()))
    return frames_analysis_array, list(frames_analysis.keys())