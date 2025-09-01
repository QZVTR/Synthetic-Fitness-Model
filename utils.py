import torch
from pathlib import Path

def saveModel(model: torch.nn.Module,
               targetDir: str,
               modelName: str):
  
  # Create target directory
  targetDirPath = Path(targetDir)
  targetDirPath.mkdir(parents=True,
                        exist_ok=True)

  # Create model save path
  assert modelName.endswith(".pth") or modelName.endswith(".pt"), "modelName should end with '.pt' or '.pth'"
  modelSavePath = targetDirPath / modelName

  # Save the model state_dict()
  print(f"[INFO] Saving model to: {modelSavePath}")
  torch.save(obj=model.state_dict(),
             f=modelSavePath)