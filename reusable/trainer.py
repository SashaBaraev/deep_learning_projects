import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.utils.data import DataLoader, TensorDataset

import copy
import pandas as pd


def data_loader(X, y, batch_size=64, seed=42, shuffle=True):
    # instead of modifying global random seed, use a local generator for reproducibility
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TensorDataset(X, y), shuffle=shuffle, batch_size=batch_size, generator=generator)


def evaluate_model(model, X_data, y_data, criterion, eval_batch=128):
    data = data_loader(X_data, y_data, batch_size=eval_batch, shuffle=False)
    model.eval()
    with torch.no_grad():
        total_loss = 0
        for X_batch, y_batch in data:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item() * len(X_batch)
        return total_loss / len(X_data)
    

def train_model(
    model, optimizer, criterion,    # the three main global dependencies
    xtrain, ytrain, xval, yval, patience=20, num_epochs=200, out_model='best', train_batch=64, eval_batch=128):
    
    losses = []
    
    best_val_loss = float('inf')
    best_model_state = None
    best_optimizer_state = None
    best_epoch = None
    epochs_no_improve = 0
    
    for epoch in range(1, num_epochs+1):
        model.train()
        for X_batch, y_batch in data_loader(xtrain, ytrain, batch_size=train_batch, seed=epoch):
            optimizer.zero_grad()
            y_pred = model(X_batch)
            
            assert y_pred.shape == y_batch.shape, f"Expected {y_batch.shape}, got {y_pred.shape}"
            loss = criterion(y_pred, y_batch)
            
            loss.backward()
            optimizer.step()

        # evaluate
        train_loss = evaluate_model(model, xtrain, ytrain, criterion, eval_batch)
        val_loss = evaluate_model(model, xval, yval, criterion, eval_batch)
        losses.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())    # THIS IS VERY IMPORTANT TO AVOID LINKING TO THE CURRENT MODEL STATE
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    checkpoint = {
            "model_state": best_model_state,
            "optimizer_state": best_optimizer_state,
            "best_epoch": best_epoch,
            "best_loss": best_val_loss
        }
    
    torch.save(checkpoint, f"{model.__class__.__name__}_{best_epoch}_checkpoint.pt")
    
    if out_model == 'best':
        model.load_state_dict(best_model_state)
        optimizer.load_state_dict(best_optimizer_state)
    elif out_model == 'last': pass  # keep the model in its last state (no changes needed)
    else: raise ValueError(f"Invalid value for out_model: {out_model}")
    
    return pd.DataFrame(losses)
        