from data import DETRData
from model import DETR
from loss import DETRLoss, HungarianMatcher
from torch.utils.data import DataLoader 
from torch import optim, load, save
from colorama import Fore  
from utils.logger import get_logger
from utils.rich_handlers import TrainingHandler, rich_training_context
from utils.setup import get_classes
import glob
import os
import sys 
import torch
from utils.boxes import stacker


def find_latest_checkpoint() -> str:
    """Return the best or most recent trained checkpoint, falling back to pretrained weights."""
    if os.path.isfile("checkpoints/best_model.pt"):
        return "checkpoints/best_model.pt"
    candidates = [
        path for path in glob.glob("checkpoints/*_model.pt") + glob.glob("pretrained/*_model.pt")
        if os.path.basename(path) != "best_model.pt"
    ]
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return "pretrained/4426_model.pt"


if __name__ == '__main__': 
    # Initialize logger and handlers
    logger = get_logger("training")
    logger.print_banner()

    if not torch.cuda.is_available():
        logger.error(
            f"CUDA GPU not available (torch={torch.__version__}, torch.version.cuda={torch.version.cuda}). "
            "Run 'uv sync' in SignDETR/ to install CUDA-enabled PyTorch before training."
        )
        sys.exit(1)

    device = torch.device("cuda")
    use_cuda = True
    device_label = torch.cuda.get_device_name(0)
    
    train_dataset = DETRData('data/train') 
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=stacker,
        drop_last=True,
        pin_memory=use_cuda,
    ) 

    test_dataset = DETRData('data/test', train=False) 
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=4,
        collate_fn=stacker,
        drop_last=True,
        pin_memory=use_cuda,
    ) 

    classes = get_classes()
    num_classes = len(classes)
    model = DETR(num_classes=num_classes)
    resume_checkpoint = find_latest_checkpoint()
    model.load_pretrained(resume_checkpoint)
    model.to(device)
    model.log_model_info()
    model.train() 

    opt = optim.Adam(model.parameters(), lr=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=30, T_mult=2)

    weights = {'class_weighting': 1, 'bbox_weighting': 5, 'giou_weighting': 2}
    matcher = HungarianMatcher(weights)
    criterion = DETRLoss(num_classes=num_classes, matcher=matcher, weight_dict=weights, eos_coef=0.1).to(device)

    train_batches = len(train_dataloader)
    test_batches = len(test_dataloader)
    start_epoch = 3000
    additional_epochs = 4000
    end_epoch = start_epoch + additional_epochs
    os.makedirs("checkpoints", exist_ok=True)
    
    # Log training configuration
    training_config = {
        "Device": device_label,
        "Resume Checkpoint": resume_checkpoint,
        "Epoch Range": f"{start_epoch} -> {end_epoch - 1} (+{additional_epochs})",
        "Num Classes": num_classes,
        "Batch Size": 4,
        "Train Batches": train_batches,
        "Test Batches": test_batches,
        "Learning Rate": 1e-5,
        "Optimizer": "Adam",
        "Scheduler": "CosineAnnealingWarmRestarts"
    }
    logger.print_table("🏋️ Training Configuration", list(training_config.keys()), [list(training_config.values())])
    
    # Establish baseline test loss from resumed model so best_model.pt only saves true improvements
    model.eval()
    baseline_test_loss = 0.0
    with torch.no_grad():
        for X, y in test_dataloader:
            X = X.to(device, non_blocking=use_cuda)
            y = [{k: v.to(device, non_blocking=use_cuda) for k, v in t.items()} for t in y]
            yhat = model(X)
            loss_dict = criterion(yhat, y)
            weight_dict = criterion.weight_dict
            losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
            baseline_test_loss += losses.item()
    best_test_loss = baseline_test_loss / test_batches
    logger.info(f"Baseline test loss from {resume_checkpoint}: {best_test_loss:.5f}")

    # Start training with rich context
    with rich_training_context() as training_handler:
        for epoch in range(start_epoch, end_epoch): 
            with training_handler.create_training_progress() as epoch_progress:
                epoch_task = epoch_progress.add_task(f"[bold blue] Progress {epoch+1}/{end_epoch}", train_loss=0.0, test_loss=0.0, total=train_batches)
                # Training phase
                model.train()
                train_epoch_loss = 0.0 
            
                # Create progress bar for current epoch
                for batch_idx, batch in enumerate(train_dataloader): 
                    X, y = batch
                    X = X.to(device, non_blocking=use_cuda)
                    y = [{k: v.to(device, non_blocking=use_cuda) for k, v in t.items()} for t in y]
                    try: 
                        yhat = model(X) 
                        yhat_classes = yhat['pred_logits'] 
                        yhat_bb = yhat['pred_boxes'] 
                        loss_dict = criterion(yhat, y) 
                        weight_dict = criterion.weight_dict
                        
                        # Ensure we sum exactly over the expected weighted keys, and keep tensor dtype
                        losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                        
                        # Calculate loss 
                        train_epoch_loss += losses.item() 
                        
                        # Zero grads
                        opt.zero_grad()
                        
                        # Backward
                        losses.backward()
                        # Apply
                        opt.step()
                        
                        # Update progress
                        epoch_progress.update(epoch_task, advance=1, train_loss=round(train_epoch_loss/train_batches,5))
                        
                    except Exception as e: 
                        logger.error(f"Training error at epoch {epoch}, batch {batch_idx}: {str(e)}")
                        logger.error(f"Batch targets: {str(y)}")
                        sys.exit()
            
                # Progress lr 
                scheduler.step()
            
                # Test phase
                model.eval()
                test_epoch_loss = 0.0
                with torch.no_grad():
                    for batch_idx, batch in enumerate(test_dataloader):
                        X, y = batch
                        X = X.to(device, non_blocking=use_cuda)
                        y = [{k: v.to(device, non_blocking=use_cuda) for k, v in t.items()} for t in y]
                        yhat = model(X)
                        loss_dict = criterion(yhat, y) 
                        weight_dict = criterion.weight_dict
                        losses = loss_dict['labels']['loss_ce']*weight_dict['class_weighting'] + loss_dict['boxes']['loss_bbox']*weight_dict['bbox_weighting'] + loss_dict['boxes']['loss_giou']*weight_dict['giou_weighting']
                        
                        # Calculate loss 
                        test_epoch_loss += losses.item() 
                        epoch_progress.update(epoch_task, advance=0, test_loss=round(test_epoch_loss/test_batches,5))

                avg_test_loss = test_epoch_loss / test_batches
                if avg_test_loss < best_test_loss:
                    best_test_loss = avg_test_loss
                    best_path = "checkpoints/best_model.pt"
                    save(model.state_dict(), best_path)
                    training_handler.save_checkpoint_status(best_path, epoch)
                
                # Save periodic checkpoints
                if epoch % 200 == 0 and epoch != 0: 
                    checkpoint_path = f"checkpoints/{epoch}_model.pt"
                    save(model.state_dict(), checkpoint_path)
                    training_handler.save_checkpoint_status(checkpoint_path, epoch)
            
    # Final save
    save(model.state_dict(), f"checkpoints/{epoch}_model.pt")
