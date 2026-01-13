import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score

from ResNet import ResNet101
from dataloader import get_train_val_loaders

DATA_ROOT = './data'
SAVE_PATH = 'best_model.pth'

BATCH_SIZE = 8
EPOCHS = 30
LR = 0.0001
DEVICE = torch.device("cpu")

def train():
    train_loader, val_loader, num_classes = get_train_val_loaders(DATA_ROOT, BATCH_SIZE)

    model = ResNet101(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_f1 = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        val_loss, val_f1 = evaluate(model, val_loader, criterion)

        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), SAVE_PATH)

def evaluate(model, loader, criterion):
    model.eval()
    val_loss = 0.0
    preds, labels_all = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            preds.extend(outputs.argmax(1).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

    f1 = f1_score(labels_all, preds, average='macro')
    return val_loss / len(loader), f1

if __name__ == '__main__':
    train()
