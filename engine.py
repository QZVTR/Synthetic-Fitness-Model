import torch
from tqdm.auto import tqdm
from typing import Dict, List, Tuple

def trainStep(model, dataloader, loss_fn, optimizer, device):
    model.train()

    trainLoss, trainAcc = 0, 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        yPred = model(X)

        loss = loss_fn(yPred, y)
        trainLoss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        yPredClass = torch.argmax(yPred, dim=1)
        trainAcc += (yPredClass == y).sum().item() / len(yPred)

    trainLoss = trainLoss / len(dataloader)
    trainAcc = trainAcc / len(dataloader)

    return trainLoss, trainAcc

def testStep(model, dataloader, loss_fn, device):
    model.eval()
    testLoss = 0
    correct = 0
    total = 0

    with torch.no_grad():  #torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            yPred = model(X)

            loss = loss_fn(yPred, y)
            testLoss += loss.item()

            predicted = torch.argmax(yPred, dim=1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

    testLoss = testLoss / len(dataloader)
    accuracy = correct / total

    return testLoss, accuracy


def train(model: torch.nn.Module, 
          trainDataLoader: torch.utils.data.DataLoader, 
          testDataLoader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device) -> Dict[str, List]:

  
  results = {"train_loss": [],
      "train_acc": [],
      "test_loss": [],
      "test_acc": []
  }

  
  for epoch in tqdm(range(epochs)):
      train_loss, train_acc = trainStep(
                                model=model,
                                dataloader=trainDataLoader,
                                loss_fn=loss_fn,
                                optimizer=optimizer,
                                device=device
                            )
      
      test_loss, test_acc = testStep(
                                model=model,
                                dataloader=testDataLoader,
                                loss_fn=loss_fn,
                                device=device
                            )
      print(
          f"Epoch: {epoch+1} | "
          f"train_loss: {train_loss:.4f} | "
          f"train_acc: {train_acc:.4f} | "
          f"test_loss: {test_loss:.4f} | "
          f"test_acc: {test_acc:.4f}"
      )

      
      results["train_loss"].append(train_loss)
      results["train_acc"].append(train_acc)
      results["test_loss"].append(test_loss)
      results["test_acc"].append(test_acc)

 
  return results