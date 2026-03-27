import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
import numpy as np
import random

from configs.data_model_configs import HMDB_UCF_full, HMDB_UCF_small

class Load_Dataset(Dataset):
    # This is the original class from causal_ot, keep it for compatibility
    def __init__(self, dataset, normalize):
        super(Load_Dataset, self).__init__()
        X_train = dataset["samples"]
        y_train = dataset["labels"]
        if isinstance(X_train, np.ndarray):
            X_train = torch.from_numpy(X_train)
            y_train = torch.from_numpy(y_train).long()
        if len(X_train.shape) < 3:
            X_train = X_train.unsqueeze(2)
        if X_train.shape.index(min(X_train.shape[1], X_train.shape[2])) != 1:
            X_train = X_train.permute(0, 2, 1)
        self.x_data = X_train
        self.y_data = y_train
        self.len = X_train.shape[0]

    def __getitem__(self, index):
        return self.x_data[index].float(), self.y_data[index].long()

    def __len__(self):
        return self.len

class Load_TA3N_Dataset(Dataset):
    """
    New Dataset class to load TA3N features from .txt list files.
    """
    def __init__(self, root_path, list_file, num_segments=5):
        super(Load_TA3N_Dataset, self).__init__()
        self.root_path = root_path
        self.list_file = list_file
        self.num_segments = num_segments
        self.video_list = [line.strip().split(' ') for line in open(os.path.join(self.root_path, list_file))]

    def _sample_indices(self, num_frames):
        """
        Samples a fixed number of frames from a video.
        """
        if num_frames > self.num_segments:
            average_duration = (num_frames - 1) // self.num_segments
            offsets = np.multiply(list(range(self.num_segments)), average_duration) + np.random.randint(average_duration, size=self.num_segments)
        else:
            offsets = np.zeros((self.num_segments,), dtype=int)
        return offsets + 1

    def __getitem__(self, index):
        record = self.video_list[index]
        feature_path = record[0].replace('dataset/', 'video_dataset/') # IMPORTANT: Update this path based on your root folder
        num_frames = int(record[1])
        label = int(record[2])

        segment_indices = self._sample_indices(num_frames)
        
        frames = []
        for seg_ind in segment_indices:
            p = int(seg_ind)
            # Ensure index is within bounds
            p = min(p, num_frames)
            try:
                # Assuming .t7 files are in the specified path
                feat = torch.load(os.path.join(feature_path, 'img_{:05d}.t7'.format(p)))
                frames.append(feat)
            except FileNotFoundError:
                print(f"Warning: File not found {os.path.join(feature_path, 'img_{:05d}.t7'.format(p))}. Using first frame instead.")
                feat = torch.load(os.path.join(feature_path, 'img_00001.t7'))
                frames.append(feat)

        # Stack features: (num_segments, feature_dim) -> (feature_dim, num_segments)
        feature_tensor = torch.stack(frames).permute(1, 0)
        
        return feature_tensor.float(), torch.tensor(label).long()

    def __len__(self):
        return len(self.video_list)


def data_generator(data_path, domain_id, dataset_configs, hparams):
    """
    Modified data_generator to handle both .pt and .txt list files.
    """
    is_ta3n_dataset = isinstance(dataset_configs, (HMDB_UCF_small, HMDB_UCF_full))

    if is_ta3n_dataset:
        # For TA3N datasets, load from .txt list files
        train_list_file = f'train_{domain_id}.txt'
        test_list_file = f'test_{domain_id}.txt' # Assuming you've named val list as test
        
        # The data path should point to your 'all_list' directory for the list files
        # and the root of 'video_dataset' for loading features
        list_file_path = os.path.join("video_dataset", "all_list")
        
        # Let's adjust the filenames to match your original structure
        if "small" in data_path:
             train_list_file = f'list_{domain_id}_train_hmdb_ucf_small-feature.txt'
             test_list_file = f'list_{domain_id}_val_hmdb_ucf_small-feature.txt'
        else: # full
             train_list_file = f'list_{domain_id}_train_hmdb_ucf-feature.txt'
             test_list_file = f'list_{domain_id}_val_hmdb_ucf-feature.txt'

        train_dataset = Load_TA3N_Dataset(list_file_path, train_list_file, num_segments=dataset_configs.sequence_len)
        test_dataset = Load_TA3N_Dataset(list_file_path, test_list_file, num_segments=dataset_configs.sequence_len)
    else:
        # Original logic for .pt files
        train_file = os.path.join(data_path, "train_" + domain_id + ".pt")
        test_file = os.path.join(data_path, "test_" + domain_id + ".pt")
        if not os.path.exists(train_file) or not os.path.exists(test_file):
            raise FileNotFoundError(f"CausalOT data files not found for domain {domain_id} in {data_path}")
        train_dataset_dict = torch.load(train_file)
        test_dataset_dict = torch.load(test_file)
        train_dataset = Load_Dataset(train_dataset_dict, dataset_configs.normalize)
        test_dataset = Load_Dataset(test_dataset_dict, dataset_configs.normalize)

    # Dataloaders
    batch_size = hparams["batch_size"]
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=4)
    
    return train_loader, test_loader

def few_shot_data_generator(data_loader, dataset_configs):
    """
    Modified few_shot_data_generator to work with datasets that load sample by sample.
    """
    print("Collecting data for few-shot generation...")
    # --- Step 1: Collect all data from the data_loader ---
    all_x_data = []
    all_y_data = []
    # Use tqdm for progress indication if available
    try:
        from tqdm import tqdm
        data_iterator = tqdm(data_loader, desc="Loading data for few-shot")
    except ImportError:
        data_iterator = data_loader

    for x_batch, y_batch in data_iterator:
        all_x_data.append(x_batch)
        all_y_data.append(y_batch)

    if not all_x_data:
        print("Warning: No data collected for few-shot generation.")
        # Return an empty loader or handle as appropriate
        empty_dataset = {"samples": torch.empty(0), "labels": torch.empty(0)}
        empty_ds_obj = Load_Dataset(empty_dataset, normalize=False)
        return DataLoader(dataset=empty_ds_obj, batch_size=1, shuffle=False, num_workers=0)


    # Concatenate all batches
    x_data = torch.cat(all_x_data, dim=0)
    y_data = torch.cat(all_y_data, dim=0)
    print(f"Collected data shape: x={x_data.shape}, y={y_data.shape}")


    # --- Step 2: Perform few-shot sampling (original logic) ---
    if not isinstance(y_data, (np.ndarray)):
        y_data_np = y_data.numpy() # Keep original y_data tensor for later use

    NUM_SAMPLES_PER_CLASS = 5
    unique_labels = np.unique(y_data_np)
    NUM_CLASSES = len(unique_labels)
    # Map potentially non-contiguous labels to 0..NUM_CLASSES-1 for indexing
    label_map = {label: i for i, label in enumerate(unique_labels)}
    inverse_label_map = {i: label for label, i in label_map.items()}

    print(f"Unique labels found: {unique_labels}, Number of classes: {NUM_CLASSES}")

    samples_count_dict = {i: 0 for i in range(NUM_CLASSES)}

    y_list = y_data_np.tolist()
    counts = {label: y_list.count(label) for label in unique_labels}
    print(f"Counts per original label: {counts}")

    for original_label, count in counts.items():
        mapped_label = label_map[original_label]
        samples_count_dict[mapped_label] = min(count, NUM_SAMPLES_PER_CLASS)

    print(f"Samples to select per mapped class: {samples_count_dict}")

    samples_ids = {}
    for original_label in unique_labels:
         mapped_label = label_map[original_label]
         samples_ids[mapped_label] = np.where(y_data_np == original_label)[0]
         # print(f"Indices for original label {original_label} (mapped to {mapped_label}): {len(samples_ids[mapped_label])} samples")


    selected_ids = {}
    selected_indices_flat = [] # Keep track of all selected indices
    for mapped_label in range(NUM_CLASSES):
        num_to_select = samples_count_dict[mapped_label]
        available_indices = list(samples_ids[mapped_label])
        if num_to_select > len(available_indices):
             print(f"Warning: Trying to select {num_to_select} samples for class {inverse_label_map[mapped_label]}, but only {len(available_indices)} available. Selecting all.")
             num_to_select = len(available_indices)

        if num_to_select == 0:
             print(f"Warning: No samples selected for class {inverse_label_map[mapped_label]}.")
             selected_ids[mapped_label] = []
             continue

        selected_ids[mapped_label] = random.sample(available_indices, num_to_select)
        selected_indices_flat.extend(selected_ids[mapped_label])
        # print(f"Selected {len(selected_ids[mapped_label])} indices for mapped class {mapped_label}")


    if not selected_indices_flat:
         print("Warning: No samples selected in total for few-shot dataset.")
         # Return an empty loader
         empty_dataset = {"samples": torch.empty(0), "labels": torch.empty(0)}
         empty_ds_obj = Load_Dataset(empty_dataset, normalize=False)
         return DataLoader(dataset=empty_ds_obj, batch_size=1, shuffle=False, num_workers=0)


    # Select the samples according to the selected random ids
    selected_x = x_data[selected_indices_flat]
    selected_y = y_data[selected_indices_flat] # Use the original tensor y_data


    few_shot_dataset_dict = {"samples": selected_x, "labels": selected_y}
    print(f"Few-shot data shape: x={selected_x.shape}, y={selected_y.shape}")

    # --- Step 3: Create a new Dataset and DataLoader ---
    # Use the standard Load_Dataset as it expects data in memory
    few_shot_dataset_obj = Load_Dataset(few_shot_dataset_dict, normalize=False) # No normalization needed usually for eval

    # Dataloaders - Batch size can be len(few_shot_dataset_obj) if needed, or smaller
    few_shot_loader = DataLoader(dataset=few_shot_dataset_obj,
                                 batch_size=len(few_shot_dataset_obj), # Load all few-shot samples at once
                                 shuffle=False, # Usually False for evaluation
                                 drop_last=False,
                                 num_workers=0)
    print("Few-shot DataLoader created.")
    return few_shot_loader
def generator_percentage_of_data(data_loader):
    x_data = data_loader.dataset.x_data
    y_data = data_loader.dataset.y_data

    X_train, X_val, y_train, y_val = train_test_split(x_data, y_data, test_size=0.1, random_state=0)

    few_shot_dataset = {"samples": X_val, "labels": y_val}
    # Loading datasets
    few_shot_dataset = Load_Dataset(few_shot_dataset, None)

    few_shot_loader = torch.utils.data.DataLoader(dataset=few_shot_dataset, batch_size=32,
                                                  shuffle=True, drop_last=True, num_workers=0)
    return few_shot_loader
