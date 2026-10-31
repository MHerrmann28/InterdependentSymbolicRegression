from multiprocessing import Process, current_process
from Utils.cache import RewardTrainSample, RewardEvalSample
import h5py
import pickle
import numpy as np
import torch as T
from pathlib import Path
import queue


class CollectServer(Process):
    def __init__(self, cfg, dq, stop_event, mode):
        super().__init__()
        self.cfg = cfg
        self.dq = dq
        self.stop_event = stop_event
        self.n_entries_current = 0
        self.n_entries_total = 0
        self.current_file_idx = 0
        self.mode = mode
        self.couple_mode = self.cfg.couple_mode
        self.samples = []
        self.path = self.get_path()
        self.name = "CollectionServer"
        self.create_folders()

    def get_path(self):
        return f"data/{self.couple_mode}/P2/{self.mode}"

    def create_folders(self):
        Path(self.path).mkdir(parents=True, exist_ok=True)

    def run(self):
        self.create_metadata_file()
        print(f"{self.name}: Current process PID: {current_process().pid}")
        while not self.stop_event.is_set():
            try:
                data = self.dq.get(timeout=0.5)
                self.store_data(data)

                if self.n_entries_current >= self.cfg.n_entries_per_file:
                    self.save_file()
            except queue.Empty:
                continue
        self.save_file()
        print(f"{self.name}: Current process PID: {current_process().pid} terminated.")

    def store_data(self, data):
        for state in data['data']:
            if self.mode == 'eval':
                self.samples.append(RewardEvalSample(state['points_ind'],
                                                     state['points_dep'],
                                                     state['graph'],
                                                     state['reward'],
                                                     state['n_c']))
            else:
                l = len(state['graph'].x) + 1
                mask = np.zeros(state['actions'][0].shape[0], )
                mask[:l] = 1
                self.samples.append(RewardTrainSample(state['points_ind'],
                                                      state['points_dep'],
                                                      state['graph'],
                                                      state['actions'],
                                                      mask,
                                                      l,
                                                      state['reward']))

            self.n_entries_current += 1

    def create_metadata_file(self):
        file = h5py.File(self.path + f"/meta.h5", "w")
        file.create_dataset("n_entries", data=self.n_entries_total)
        file.create_dataset("entries_per_file", data=self.cfg.n_entries_per_file)
        file.close()

    def update_metadata_file(self):
        file = h5py.File(self.path + "/meta.h5", "a")
        file["n_entries"][...] = self.n_entries_total
        file.close()

    def save_file(self):
        file = h5py.File(self.path + f"/{self.current_file_idx}.h5", "a")
        for i, sample in enumerate(self.samples[:self.cfg.n_entries_per_file]):
            data = pickle.dumps(sample)
            file.create_dataset(str(i), data=np.frombuffer(data, dtype=np.uint8))
            self.n_entries_total += 1

        file.close()
        self.update_metadata_file()
        print(f"File #{self.current_file_idx} written successfully.")
        self.current_file_idx += 1
        self.reset()

    def reset(self):
        self.n_entries_current -= self.cfg.n_entries_per_file
        self.samples = self.samples[self.cfg.n_entries_per_file:]
