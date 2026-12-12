from torch.utils.data import DataLoader, Subset
from qm9.data.utils import initialize_datasets
from qm9.args import init_argparse
from qm9.data.collate import collate_fn
import torch

# Scalar targets from the QM9 property table and their units after loading.
QM9_PROPERTY_UNITS = {
    'alpha': 'bohr3',
    'mu': 'D',
    'r2': 'bohr2',
    'homo': 'eV',
    'lumo': 'eV',
    'gap': 'eV',
    'zpve': 'meV',
    'U0': 'eV',
    'U': 'eV',
    'H': 'eV',
    'G': 'eV',
    'Cv': 'cal_per_mol_K',
    'A': 'GHz',
    'B': 'GHz',
    'C': 'GHz',
}

# All energy targets in the source QM9 files are in Hartree.
HARTREE_CONVERSIONS = {'eV': 27.2114, 'meV': 27211.4}


def retrieve_dataloaders(batch_size, num_workers=1, *, data_dir=None, train_size=None, seed=1):
    # Initialize dataloader
    args = init_argparse('qm9')
    args, datasets, num_species, charge_scale = initialize_datasets(args, data_dir or args.datadir, 'qm9',
                                                                    subtract_thermo=args.subtract_thermo,
                                                                    force_download=args.force_download,
                                                                    shuffle=False,
                                                                    )
    conversions = {
        name: HARTREE_CONVERSIONS[unit]
        for name, unit in QM9_PROPERTY_UNITS.items() if unit in HARTREE_CONVERSIONS
    }

    for dataset in datasets.values():
        dataset.convert_units(conversions)


    train = datasets['train']
    size = len(train) if train_size is None else train_size
    if not 1 <= size <= len(train):
        raise ValueError(f'train size must be between 1 and {len(train)}')
    subset_generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train), generator=subset_generator)[:size].tolist()
    # ProcessedDataset has no internal permutation, so these are NPZ row indices.
    datasets['train'] = Subset(train, indices)

    dataloaders = {split: DataLoader(dataset,
                                     batch_size=batch_size,
                                     shuffle=split == 'train',
                                     generator=torch.Generator().manual_seed(seed + (1 if split == 'train' else 0)),
                                     num_workers=num_workers,
                                     collate_fn=collate_fn)
                         for split, dataset in datasets.items()}

    return dataloaders, charge_scale



def batch_stack(props):
    """
    Stack a list of torch.tensors so they are padded to the size of the
    largest tensor along each axis.

    Parameters
    ----------
    props : list of Pytorch Tensors
        Pytorch tensors to stack

    Returns
    -------
    props : Pytorch tensor
        Stacked pytorch tensor.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return torch.tensor(props)
    elif props[0].dim() == 0:
        return torch.stack(props)
    else:
        return torch.nn.utils.rnn.pad_sequence(props, batch_first=True, padding_value=0)


def drop_zeros(props, to_keep):
    """
    Function to drop zeros from batches when the entire dataset is padded to the largest molecule size.

    Parameters
    ----------
    props : Pytorch tensor
        Full Dataset


    Returns
    -------
    props : Pytorch tensor
        The dataset with  only the retained information.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return props
    elif props[0].dim() == 0:
        return props
    else:
        return props[:, to_keep, ...]


if __name__ == '__main__':
    '''
    dataloader = retrieve_dataloaders(batch_size=64)
    for i, batch in enumerate(dataloader['train']):
        print(i)
    '''
