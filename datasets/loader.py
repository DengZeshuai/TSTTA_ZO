from bisect import bisect_right

import numpy as np
from torch.utils.data import DataLoader, Dataset

from datasets.build import build_dataset


class SequentialSplitDataset(Dataset):
    """Concatenate chronological dataset splits without mixing their windows."""

    def __init__(self, datasets, split_names):
        self.datasets = list(datasets)
        self.split_names = list(split_names)
        self.split_lengths = {
            name: len(dataset)
            for name, dataset in zip(self.split_names, self.datasets)
        }
        self.cumulative_lengths = []
        running = 0
        for dataset in self.datasets:
            running += len(dataset)
            self.cumulative_lengths.append(running)
        first = self.datasets[0]
        # CoBA only uses len(dataset.test) in its final stream-length assertion.
        self.test = np.empty(
            running + first.seq_len + first.pred_len - 1, dtype=np.uint8
        )

    def __len__(self):
        return self.cumulative_lengths[-1]

    def __getitem__(self, index):
        dataset_index = bisect_right(self.cumulative_lengths, index)
        previous = (
            0 if dataset_index == 0 else self.cumulative_lengths[dataset_index - 1]
        )
        return self.datasets[dataset_index][index - previous]


def construct_loader(cfg, split, batch_size=None):
    if split == "train":
        batch_size = cfg.TRAIN.BATCH_SIZE
        shuffle = cfg.TRAIN.SHUFFLE
        drop_last = cfg.TRAIN.DROP_LAST
    elif split == "val":
        batch_size = cfg.VAL.BATCH_SIZE
        shuffle = cfg.VAL.SHUFFLE
        drop_last = cfg.VAL.DROP_LAST
    elif split == "test":
        batch_size = cfg.TEST.BATCH_SIZE if batch_size is None else batch_size
        shuffle = cfg.TEST.SHUFFLE
        drop_last = cfg.TEST.DROP_LAST
    elif split == "tta_train":
        batch_size = cfg.TRAIN.BATCH_SIZE if batch_size is None else batch_size
        shuffle = cfg.TEST.SHUFFLE
        drop_last = cfg.TEST.DROP_LAST
        split = "train"
    else:
        raise ValueError

    dataset = build_dataset(cfg, split)

    # 针对扰动数据集（测试阶段），使用按文件顺序与连续窗口分组的 batch sampler，
    # 确保一个 batch 内样本来自同一 CSV 且时间连续，避免一次性读取全部数据导致内存压力。
    if split == "test" and hasattr(dataset, "build_batch_sampler"):
        batch_sampler = dataset.build_batch_sampler(batch_size=batch_size, drop_last=drop_last)
    else:
        batch_sampler = None

    if batch_sampler is not None:
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
            drop_last=drop_last,
        )

    return loader


def get_train_dataloader(cfg):
    return construct_loader(cfg, "train")

def get_olspcd_train_dataloader(cfg):
    """Return the canonical complete design set for OLSPCD fitting.

    OLSPCD is solved in one closed-form pass. Shuffling is unnecessary and
    drop_last would change the regression problem by discarding observations.
    A single worker also makes the sample order independent of worker
    scheduling and is deliberately local to OLSPCD rather than changing the
    training behavior of gradient-based models.
    """
    dataset = build_dataset(cfg, "train")
    return DataLoader(
        dataset,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )


def get_val_dataloader(cfg):
    return construct_loader(cfg, "val")


def get_test_dataloader(cfg, batch_size=None):
    return construct_loader(cfg, "test", batch_size=batch_size)

def get_tta_train_dataloader(cfg, batch_size=None):
    return construct_loader(cfg, "tta_train", batch_size=batch_size)

def get_domain_shift_dataloader(cfg, batch_size=None):
    orig_dataset_name = cfg.DATA.NAME
    cfg.DATA.NAME = cfg.DATA.DOMAIN_SHIFT_TARGET
    loader = construct_loader(cfg, "test", batch_size=batch_size)
    cfg.DATA.NAME = orig_dataset_name
    return loader


def get_sequential_splits_dataloader(
    cfg, split_names, batch_size=None, domain_shift=False
):
    """Build a chronological train->val->test stream for delayed-label TTA."""

    original_name = cfg.DATA.NAME
    if domain_shift:
        cfg.DATA.NAME = cfg.DATA.DOMAIN_SHIFT_TARGET
    try:
        datasets = [build_dataset(cfg, split) for split in split_names]
    finally:
        cfg.DATA.NAME = original_name
    dataset = SequentialSplitDataset(datasets, split_names)
    effective_batch_size = len(dataset) if batch_size is None else batch_size
    return DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        drop_last=False,
    )
