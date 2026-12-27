import os
import random
import time
import numpy as np
import torch
from Evaluation_matrices import auc, f1, precision, recall, specificity


def set_seed(seed=42):
    '''
    Fix the random numbers, so the training can be repeated with close results
    Inputs : seed --> any integer
    '''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def calculate_metrics(loss, logits, labels):
    '''
    Calculate all the metrics, used for both the training and the validation data
    Inputs : loss --> average loss
             logits, labels --> output of the model and true labels of all the images
    Outputs: results --> dictionary of loss, auc, precision, recall, f1 and specificity
             y_pred --> probability of cardiomegaly for each image
    '''
    y_true = labels.cpu().numpy().ravel()
    y_pred = torch.sigmoid(logits).cpu().numpy().ravel()

    results = {
        'loss': loss,
        'auc': auc(y_true, y_pred),
        'precision': precision(y_true, y_pred),
        'recall': recall(y_true, y_pred),
        'f1': f1(y_true, y_pred),
        'specificity': specificity(y_true, y_pred),
    }

    return results, y_pred


def print_progress(step, steps, start_time, results, end=''):
    '''
    Print the progress bar and the results on the same line, like Keras
    Inputs : step, steps --> current step and total number of steps
             start_time --> time when the epoch started
             results --> dictionary of the values to print after the bar
             end --> '\\n' to finish the line
    '''
    width = 30
    filled = width * step // steps
    bar = '=' * width if step == steps else '=' * filled + '>' + '.' * (width - filled - 1)

    seconds = time.time() - start_time
    values = ''.join(f" - {name}: {value:.4e}" if name == 'lr' else f" - {name}: {value:.4f}"
                     for name, value in results.items())
    print(f"\r{step}/{steps} [{bar}] - {seconds:.0f}s {1000 * seconds / step:.0f}ms/step{values}", end=end, flush=True)


def train_one_epoch(model, generator, loss_fn, optimizer, scaler, device, label_smoothing=0.0, warmup=None):
    '''
    Train the model one time on all the training images
    Inputs : generator --> batches of the training data
             scaler --> GradScaler for mixed precision
             label_smoothing --> 0.1 changes the labels 0 and 1 to 0.05 and 0.95, only for the loss
             warmup --> scheduler that raises the learning rate after each batch, or None
    Outputs: results --> dictionary of loss, auc, precision, recall, f1 and specificity.
                         They are measured during the epoch, while the model is still learning
    '''
    model.train()
    total_loss, n_images = 0.0, 0
    all_logits, all_labels = [], []
    steps = len(generator)
    start_time = time.time()

    for step, (images, labels) in enumerate(generator, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        # Mixed precision makes the training faster on GPU
        with torch.autocast(device_type=device, enabled=device == 'cuda'):
            logits = model(images)
            loss = loss_fn(logits, labels * (1 - label_smoothing) + label_smoothing / 2)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if warmup is not None:
            warmup.step()

        total_loss += loss.item() * len(images)
        n_images += len(images)
        all_logits.append(logits.detach().float())
        all_labels.append(labels)

        # Update the line only when the bar moves
        if 30 * step // steps > 30 * (step - 1) // steps:
            print_progress(step, steps, start_time, {'loss': total_loss / n_images})

    results, _ = calculate_metrics(total_loss / n_images, torch.cat(all_logits), torch.cat(all_labels))
    return results


@torch.no_grad()
def evaluate(model, generator, loss_fn, device):
    '''
    Evaluate the model on the validation or test images
    Inputs : generator --> batches of the data, must not be shuffled
    Outputs: results --> dictionary of loss, auc, precision, recall, f1 and specificity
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
    return calculate_metrics(loss_fn(logits, labels).item(), logits, labels)


def fit(model, train_generator, val_generator, loss_fn, optimizer, save_path, epochs=20, patience=5, device='cuda',
        monitor='val_auc', label_smoothing=0.0, warmup_epochs=0):
    '''
    Train the model and save the weights of the epoch with the best monitored metric
    Inputs : model, loss_fn --> must already be on the device
             save_path --> path to save the best weights
             epochs --> max number of epochs
             patience --> stop after this number of epochs without a better monitored metric
             monitor --> validation metric used to choose the best epoch: 'val_auc', 'val_f1', 'val_recall',
                         'val_precision', 'val_specificity' or 'val_loss'
             label_smoothing --> makes the model less sure of the training labels, for example 0.1
             warmup_epochs --> number of first epochs where the learning rate rises to its full value
    Outputs: history --> dictionary with one value per epoch for each metric
    '''
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    scaler = torch.amp.GradScaler(device, enabled=device == 'cuda')
    # The loss is better when it is lower, all the other metrics are better when they are higher
    mode = 'min' if monitor == 'val_loss' else 'max'
    # Reduce the learning rate when the monitored metric stops improving
    reduce_lr = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode=mode, factor=0.5, patience=2, min_lr=1e-6)
    # Small steps at the start protect the pretrained weights
    warmup = None
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                                   total_iters=warmup_epochs * len(train_generator))

    history = {}
    best_value, best_epoch = None, 0

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        start_time = time.time()

        train_results = train_one_epoch(model, train_generator, loss_fn, optimizer, scaler, device,
                                        label_smoothing, warmup if epoch <= warmup_epochs else None)
        val_results, _ = evaluate(model, val_generator, loss_fn, device)

        # Learning rate at the end of the epoch
        train_results['lr'] = optimizer.param_groups[0]['lr']
        val_results = {'val_' + name: value for name, value in val_results.items()}
        current = val_results[monitor]
        reduce_lr.step(current)

        # Save the results of this epoch
        for name, value in {**train_results, **val_results}.items():
            history.setdefault(name, []).append(value)

        # First line for the training, second line for the validation
        steps = len(train_generator)
        print_progress(steps, steps, start_time, train_results, end='\n')
        print('validation - ' + ' - '.join(f"{name}: {value:.4f}" for name, value in val_results.items()))

        improved = best_value is None or (current < best_value if mode == 'min' else current > best_value)
        if improved:
            best_value, best_epoch = current, epoch
            torch.save(model.state_dict(), save_path)
            print(f"{monitor} improved, weights saved to {save_path}")
        elif epoch - best_epoch >= patience:
            print(f"Stopped, {monitor} did not improve for {patience} epochs")
            break

    print(f"Best {monitor}: {best_value:.4f} at epoch {best_epoch}")
    return history
