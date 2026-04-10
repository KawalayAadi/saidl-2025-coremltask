import torch
import torch.optim as optim
import matplotlib.pyplot as plt

from dataset import get_cifar10_dataloaders, inject_symmetric_noise
from model import get_resnet18
from losses import NCELoss, ActivePassiveLoss
from train import train_one_epoch, evaluate_model

def run_experiment(noise_rate, loss_type="CE", epochs=5):
    # setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Starting Experiment: Noise Rate={noise_rate}, Loss={loss_type} on {device} ---")

    # load and inject noise
    trainset, testset, trainloader, testloader = get_cifar10_dataloaders(batch_size=128)
    if noise_rate > 0:
        trainset = inject_symmetric_noise(trainset, noise_rate)

    # init model
    model = get_resnet18(num_classes=10).to(device)

    # select a loss function
    if loss_type == "CE":
        criterion = torch.nn.CrossEntropyLoss()
    elif loss_type == "NCE":
        criterion = NCELoss(num_classes=10)
    elif loss_type == "APL":
        criterion = ActivePassiveLoss(alpha=1.0, beta=1.0, num_classes=10)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # train loop
    test_accuracies = []
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        train_loss, train_acc = train_one_epoch(model, trainloader, criterion, optimizer, device)
        test_loss, test_acc = evaluate_model(model, testloader, criterion, device)
        
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        test_accuracies.append(test_acc)

    return test_accuracies

if __name__ == '__main__':
    # Let's run a quick 3-epoch test to make sure everything works
    # We will test standard Cross-Entropy against our Active-Passive Loss
    noise = 0.4
    
    ce_acc = run_experiment(noise_rate=noise, loss_type="CE", epochs=3)
    apl_acc = run_experiment(noise_rate=noise, loss_type="APL", epochs=3)
    
    # plot results
    plt.plot(range(1, 4), ce_acc, label='Cross-Entropy (CE)', marker='o')
    plt.plot(range(1, 4), apl_acc, label='Active-Passive Loss (APL)', marker='x')
    plt.title(f"Test Accuracy with {noise*100}% Symmetric Noise")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.savefig('noise_comparison_plot.png')
    print("\nExperiment complete! Saved plot as noise_comparison_plot.png")