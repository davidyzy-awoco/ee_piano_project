import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import pretty_midi

from pathlib import Path
from remotezip import RemoteZip

data = Path("data")
midi_files = data / "maestro-v3.0.0"
meta_csv = data / "maestro-v3.0.0.csv"
processed_data = data / "features"

audio_zip_url = ("https://storage.googleapis.com/magentadata/" "datasets/maestro/v3.0.0/maestro-v3.0.0.zip")

# max frequency is 8000 Hz per Nyquist sampling theorem.
# highest piano key is C8 which is approximately 4186 Hz.
# f_max = sampling_rate/2 = 8000 Hz.
sampling_rate = 16000

# hope length is the distance between consecutive CQT frames.
# small hop length means more computation, better temporal resolution, more frequent predictions.
# large hop length means less computation, lower temporal resolution, and less frequent predictions.
hop_length = 512

# frequency of lowest note on piano A0 27.5 Hz.
fmin = 27.5

# frequency bins per octave
# frequency bin is a particular region in the transformed audio.
# choosing 36 means that there are 3 frequency bins per semitone.
# 3 bins per semitone provides greater detail in the frequency which helps account for tuning deviations, neighboring frequency energy, and harmonic relationships.
bins_per_octave = 36

# total number of frequency bins
# 88 * 3 = 264
number_bins = 264

# audio duration
# only use 180 seconds of each recording
audio_clip = 180

# lowest MIDI pitch number
lowest_pitch = 21

# number of piano keys
number_keys = 88

# time in between CQT frames
dframes = hop_length / sampling_rate

# creates binary matrix representing which piano keys are active at each frame. 0 is inactive and 1 is active.
def build_roll(midi_path, number_frames):
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    
    piano_roll = np.zeros((number_keys, number_frames), dtype = np.uint8)
    
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        
        for note in instrument.notes:
            key = note.pitch - lowest_pitch
            
            if not 0 <= key < number_keys:
                continue
            
            start_frame = int(np.ceil(note.start / dframes))
            end_frame = int(np.ceil(note.end / dframes))
            
            start_frame = max(start_frame, 0)
            end_frame = min(end_frame, number_frames)
            
            if end_frame > start_frame:
                piano_roll[key, start_frame:end_frame] = 1
    
    return piano_roll

# processes piano recording into input features and labels them.
# applies cqt to get frequency over time over the first 180 seconds of audio
# creates two matrices (log_cqt and the piano roll)
def process_recording(recording):
    midi_path = midi_files / recording["midi_filename"]
    audio_path = midi_files / recording["audio_filename"]
    
    if not midi_path.exists():
        raise FileNotFoundError(midi_path)
    
    if not audio_path.exists():
        with RemoteZip(audio_zip_url) as zip_file:
            for filename in zip_file.namelist():
                if filename.endswith(recording["audio_filename"]):
                    zip_file.extract(filename, path = data)
                    break
                
    audio, sr = librosa.load(audio_path, sr = sampling_rate, mono = True, duration = audio_clip)
    
    cqt = librosa.cqt(audio, sr = sr, hop_length = hop_length, fmin = fmin, n_bins = number_bins, bins_per_octave = bins_per_octave)
    
    log_cqt = np.log(np.abs(cqt) + 1e-6)
    
    number_frames = log_cqt.shape[1]
    piano_roll = build_roll(midi_path, number_frames)
    
    return log_cqt, piano_roll

# selects the recordings with 6 training, 2 validation, and 2 test recordings
def select_recordings():
    meta_data = pd.read_csv(meta_csv)
    
    recordings = meta_data[(meta_data["duration"] >= audio_clip) & (meta_data["duration"] <= 300)]
    
    train_recordings = recordings[recordings["split"] == "train"].sample(n = 6, random_state = 0)
    validation_recordings = recordings[recordings["split"] == "validation"].sample(n = 2, random_state = 0)
    test_recordings = recordings[recordings["split"] == "test"].sample(n = 2, random_state = 0)
    
    return train_recordings, validation_recordings, test_recordings
    
# prepares the dataset by splitting the recordings and then saving them as .npz
def prepare_dataset():
    processed_data.mkdir(parents = True, exist_ok = True)
    
    train_recordings, validation_recordings, test_recordings = select_recordings()
    
    splits = {
        "train": train_recordings,
        "val": validation_recordings,
        "test": test_recordings
    }
    
    for split, recordings in splits.items():
        for index, (_, recording) in enumerate(recordings.iterrows()):
            log_cqt, piano_roll = process_recording(recording)
            save_path = processed_data / f"{split}_{index}.npz"
            np.savez_compressed(save_path, logC = log_cqt, R = piano_roll)
            
            print(f"Saved {save_path}")
            print(f"CQT shape: {log_cqt.shape}")
            print(f"Piano roll shape: {piano_roll.shape}")
   
if __name__ == "__main__":         
    prepare_dataset()