import os
import random
import numpy as np
import torch
from Evaluation_matrices import auc, f1, sensitivity, specificity


def set_seed(seed=42):
    '''
    Fix the random numbers, so the training can be repeated with close results
    Inputs : seed --> any integer
    '''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, generator, loss_fn, optimizer, scaler, device):
    '''
    Train the model one time on all the training images
    Inputs : generator --> batches of the training data
             scaler --> GradScaler for mixed precision
    Outputs: average training loss
    '''
    model.train()
    total_loss = 0.0

    for images, labels in generator:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        # Mixed precision makes the training faster on GPU
        with torch.autocast(device_type=device, enabled=device == 'cuda'):
            loss = loss_fn(model(images), labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(images)

    return total_loss / len(generator.dataset)


@torch.no_grad()
def evaluate(model, generator, loss_fn, device):
    '''
    Evaluate the model on the validation or test images
    Inputs : generator --> batches of the data, must not be shuffled
    Outputs: results --> dictionary of loss, auc, f1, sensitivity and specificity
             y_pred --> probability of cardiomegaly for each image, in the order of generator.dataset.id
    '''
    model.eval()
    all_logits, all_labels = [], []

    for images, labels in generator:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=device == 'cuda'):
            all_logits.append(model(images).float())
        all_labels.append(labels.to(device))

    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    y_true = labels.cpu().numpy().ravel()
    y_pred = torch.sigmoid(logits).cpu().numpy().ravel()

    results = {
        'loss': loss_fn(logits, labels).item(),
        'auc': auc(y_true, y_pred),
        'f1': f1(y_true, y_pred),
        'sensitivity': sensitivity(y_true, y_pred),
        'specificity': specificity(y_true, y_pred),
    }

    return results, y_pred


def fit(model, train_generator, val_generator, loss_fn, optimizer, save_path, epochs=20, patience=5, device='cuda'):
    '''
    Train the model and save the weights of the epoch with the best validation AUC
    Inputs : model, loss_fn --> must already be on the device
             save_path --> path to save the best weights
             epochs --> max number of epochs
             patience --> stop after this number of epochs without a better validation AUC
    Outputs: history --> dictionary with one value per epoch for each metric
    '''
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda')
    # Reduce the learning rate when the validation AUC stops improving
    reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, min_lr=1e-6)

    history = {}
    best_auc, best_epoch = 0.0, 0

    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]['lr']
        train_loss = train_one_epoch(model, train_generator, loss_fn, optimizer, scaler, device)
        results, _ = evaluate(model, val_generator, loss_fn, device)
        reduce_lr.step(results['auc'])

        # Save the results of this epoch
        history.setdefault('loss', []).append(train_loss)
        history.setdefault('lr', []).append(lr)
        for name, value in results.items():
            history.setdefault('val_' + name, []).append(value)

        print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f} - lr: {lr:.1e} - "
              + ' - '.join(f"val_{name}: {value:.4f}" for name, value in results.items()))

        if results['auc'] > best_auc:
            best_auc, best_epoch = results['auc'], epoch
            torch.save(model.state_dict(), save_path)
            print(f"val_auc improved, weights saved to {save_path}")
        elif epoch - best_epoch >= patience:
            print(f"Stopped, val_auc did not improve for {patience} epochs")
            break

    print(f"Best val_auc: {best_auc:.4f} at epoch {best_epoch}")
    return history
