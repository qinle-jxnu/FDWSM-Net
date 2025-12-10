import torchvision
import torch
from torch.utils.data import DataLoader


def data_loader(args, root='./'):
    kwopt = {'num_workers': 8, 'pin_memory': True}
    w_size, h_size = int(16*8), int(16*8)
    trn_transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize((128, 128)),
        torchvision.transforms.RandomCrop(args.image_size),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
    ])
    test_set11_transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize((w_size, h_size)),
        torchvision.transforms.ToTensor(),
    ])
    test_bsds_transforms = torchvision.transforms.Compose([
        torchvision.transforms.Resize((w_size, h_size)),
        torchvision.transforms.ToTensor(),
    ])

    trn_dataset = torchvision.datasets.ImageFolder(root + 'dataset/train_40k', transform=trn_transforms)
    test_bsds = torchvision.datasets.ImageFolder(root + 'dataset/BSDS100', transform=test_bsds_transforms)
    test_set11 = torchvision.datasets.ImageFolder(root + 'dataset/set11', transform=test_set11_transforms)

    test_loader_bsds = DataLoader(test_bsds, batch_size=1, shuffle=True, **kwopt, drop_last=False)
    test_loader_set11 = DataLoader(test_set11, batch_size=1, shuffle=True, **kwopt, drop_last=False)

    trn_loader = DataLoader(trn_dataset, batch_size=args.batch_size, shuffle=True, **kwopt,
                            drop_last=False)

    return trn_loader, test_loader_bsds, test_loader_set11