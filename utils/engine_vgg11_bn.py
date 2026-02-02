"""
Ensemble CNN for Colon Cancer Detection using Histopathological Images

Module Description:
-------------------
Engine for training and testing VGG11 model
"""

import pickle
import torch
from pathlib import Path
from tqdm.auto import tqdm
from typing import Dict, List, Tuple

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
   
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True,
                        exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    print(f"[INFO] Saving model to: {model_save_path}")
    model.to('cpu')
    torch.save(obj=model.state_dict(),
             f=model_save_path)
    model.to('cuda')

def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device: torch.device) -> Tuple[float, float]:
  
    model.train()

    train_loss, train_acc = 0, 0

    for batch, (X, y) in enumerate(dataloader):
      
        X, y = X.to(device), y.to(device)

        y_pred = model(X)

        loss = loss_fn(y_pred, y)
        
        train_loss += loss.item() 

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1) 
        train_acc += (y_pred_class == y).sum().item()/len(y_pred) 

    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    
    
    return train_loss, train_acc

def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device) -> Tuple[float, float]:
    
    model.eval() 

    test_loss, test_acc = 0, 0

    with torch.inference_mode():
      
        for batch, (X, y) in enumerate(dataloader):
          
            X, y = X.to(device), y.to(device)

            test_pred_logits = model(X)

            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()

            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc

def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device) -> Dict[str, List]:
    
    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc": []
    }
    
    model.to(device)

    for epoch in tqdm(range(epochs)):
      try:
        train_loss, train_acc = train_step(model=model,
                                          dataloader=train_dataloader,
                                          loss_fn=loss_fn,
                                          optimizer=optimizer,
                                          device=device)
        test_loss, test_acc = test_step(model=model,
          dataloader=test_dataloader,
          loss_fn=loss_fn,
          device=device)
        torch.cuda.empty_cache()
        if epoch % 5 == 0:
          save_model(model=model,target_dir='models/',model_name=f'vgg11_fine_tuned_{epoch}.pth')
          
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)
      except:
        save_model(model=model,target_dir='models/',model_name=f'vgg11_fine_tuned_crashed_{epoch}.pth')
        with open(f'metrics/metric_dict_vgg11_finetuned_model_crashed_{epoch}.pkl','wb') as f:
            pickle.dump(results,f)
        print("Error training the model at epoch {}".format(epoch))
        return results
    try:
        save_model(model=model,target_dir='models/',model_name='vgg11_fine_tuned_complete.pth')
        with open('metrics/metric_dict_vgg11_finetuned_model.pkl','wb') as f:
            pickle.dump(results,f)
    except:
        print('Could not save model')

    return results