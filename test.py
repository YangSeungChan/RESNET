import torch
from sklearn.metrics import f1_score

from ResNet import ResNet101
from dataloader import get_test_loader

TEST_DATA_PATH = './data/test'
LOAD_PATH = 'best_model.pth'
NUM_CLASSES = 149
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def run_test():
    test_loader = get_test_loader(TEST_DATA_PATH, BATCH_SIZE)

    model = ResNet101(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(LOAD_PATH, map_location=DEVICE))
    model.eval()

    preds, labels_all = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            preds.extend(outputs.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())

    f1 = f1_score(labels_all, preds, average='macro')
    print(f"Test F1 (macro): {f1:.4f}")

if __name__ == '__main__':
    run_test()
