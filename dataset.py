import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np

def get_cifar10_dataloaders(batch_size=128):
    #normalization
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]) #mean n sd of colors in cifar 10 dataset

    # normalization for testing
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    # download and load datasets 
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    # num_workers (cpu cores) is set to 0.
    # sometimes multiprocessing errors with higher values. 
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=0)

    return trainset, testset, trainloader, testloader

def inject_symmetric_noise(dataset, noise_rate):
    
    #noise_rate: float between 0.0 and 1.0
    np.random.seed(42) # noise injection is reproducible
    
    num_classes = 10
    targets = np.array(dataset.targets)
    num_samples = len(targets)
    
    # how many labels need to be corrupted
    num_noisy = int(noise_rate * num_samples)
    
    # pick random indices to corrupt
    noisy_indices = np.random.choice(num_samples, num_noisy, replace=False)
    
    for idx in noisy_indices:
        original_label = targets[idx]
        
        # list 9 incorrect labels
        possible_labels = list(range(num_classes))
        possible_labels.remove(original_label)
        
        # random incorrect label
        new_label = np.random.choice(possible_labels)
        targets[idx] = new_label
        
    # Overwrite targets with new noisy array
    dataset.targets = targets.tolist()
    
    print(f"Injected symmetric noise at rate {noise_rate}. Corrupted {num_noisy} out of {num_samples} labels.")
    return dataset