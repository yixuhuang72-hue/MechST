import argparse
import logging
import math
import sys
import os
import numpy as np
import random

import matplotlib.pyplot as plt
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.nn as nn


from .dataio.dataset_input import DataProcessing
from .model.losses import (
    CellCallingLoss,
    NucleiEncapsulationLoss,
    OverlapLoss,
    Oversegmentation,
    PosNegMarkerLoss,
    ShearStrainEnergyLoss,      
    MechanicalLaplaceLoss,      
)
from .model.model import SegmentationModel as Network
from .utils.utils import (
    get_experiment_id,
    make_dir,
    save_fig_outputs,
)
from ..config import load_config, Config

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
   
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)
print("42")

#ASPP
class BoundaryASPP(nn.Module):
    def __init__(self, in_channels=1, out_channels=32):
        super().__init__()

        self.aspp = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3,
                          padding=3, dilation=3),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3,
                          padding=6, dilation=6),
                nn.ReLU(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3,
                          padding=9, dilation=9),
                nn.ReLU(inplace=True)
            ),
        ])

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = [branch(x) for branch in self.aspp]
        x = torch.cat(features, dim=1)
        return self.project(x)

def make_transcript_density_weight(
    expr_aug_sum,
    kernel_size=15,
    lambda_min=0.08,
    lambda_max=0.12,
):
   

    # --------------------------------------------------
    # 1. [B,H,W] -> [B,1,H,W]
    # --------------------------------------------------
    density = expr_aug_sum.float()

    if density.dim() == 3:
        density = density.unsqueeze(1)

    # --------------------------------------------------
    # 2. log compression
    # --------------------------------------------------
    density = torch.log1p(
        torch.clamp(density, min=0)
    )

    # --------------------------------------------------
    # 3. local density
    # --------------------------------------------------
    local_density = F.avg_pool2d(
        density,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
    )

    # --------------------------------------------------
    # 4. robust normalization
    # --------------------------------------------------
    B = local_density.shape[0]

    flat = local_density.flatten(1)

    p95 = torch.quantile(
        flat,
        0.95,
        dim=1,
        keepdim=True,
    )

    p95 = p95.view(B, 1, 1, 1)

    complexity = (
        local_density /
        (p95 + 1e-6)
    ).clamp(0.0, 1.0)

    # --------------------------------------------------
    # 5. map to [0.5, 2.0]
    # --------------------------------------------------
    weight_map = (
        lambda_min
        + (lambda_max - lambda_min)
        * complexity
    )

    # --------------------------------------------------
    # 6. 
    # --------------------------------------------------
 #   weight_map = weight_map / (
   #    weight_map.mean(
     #       dim=(1, 2, 3),
        #    keepdim=True
   #     ) + 1e-6
 #   )

    return weight_map

def make_boundary_weight(
    seg_pred,
    boundary_aspp,
    lambda_min=0.08,
    lambda_max=0.12,
):
    prob = torch.softmax(seg_pred, dim=1)
    P = prob[:, 1:2, :, :]

    #
    # 
    boundary_score = 4.0 * P.detach() * (1.0 - P.detach())

    #
    boundary_feature = boundary_aspp(boundary_score)


    # 
    relative_weight = 0.5 + boundary_feature
  #  relative_weight = 0.25 + 1.5 * boundary_feature

    # 
    relative_weight = relative_weight / (
        relative_weight.mean(dim=(1, 2, 3), keepdim=True) + 1e-6
    )

    # 
  #  relative_weight = torch.clamp(
   #     relative_weight,
   #     min=lambda_min / 0.10,
   #     max=lambda_max / 0.10,
 #   )
    relative_weight = torch.clamp(
        relative_weight,
        min=0.8,
        max=1.2,
    )

    # 
    weight_map = 0.10 * relative_weight

    return weight_map

def train(config: Config):
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
        stream=sys.stdout,
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    # Create experiment directories
    resume_epoch = None  # could be added
    resume_step = 0
    if resume_epoch is None:
        make_new = True
    else:
        make_new = False

    timestamp = get_experiment_id(
        make_new,
        config.experiment_dirs.dir_id,
        config.files.data_dir,
    )
    experiment_path = os.path.join(config.files.data_dir, "model_outputs", timestamp)
    make_dir(experiment_path + "/" + config.experiment_dirs.model_dir)
    make_dir(experiment_path + "/" + config.experiment_dirs.samples_dir)

    if config.training_params.model_freq <= config.testing_params.test_step:
        model_freq = config.training_params.model_freq
    else:
        model_freq = config.testing_params.test_step

    # Set up the model
    logging.info("Initialising model")

    atlas_exprs = pd.read_csv(config.files.fp_ref, index_col=0)
    n_genes = atlas_exprs.shape[1] - 3
    print("Number of genes: %d" % n_genes)

    if config.model_params.name != "custom":
        model = smp.Unet(
            encoder_name=config.model_params.name,
            encoder_weights=None,
            in_channels=n_genes,
            classes=2,
        )
    else:
        model = Network(n_channels=n_genes)

    model = model.to(device)

    boundary_aspp = BoundaryASPP(
        in_channels=1,
        out_channels=32
    ).to(device)

    # Dataloader
    logging.info("Preparing data")

    train_dataset = DataProcessing(
        config,
        isTraining=True,
        total_steps=config.training_params.total_steps,
    )
    train_loader = DataLoader(
        dataset=train_dataset, batch_size=1, shuffle=True, num_workers=0, drop_last=True
    )

    n_train_examples = len(train_loader)
    logging.info("Total number of training examples: %d" % n_train_examples)

    # Loss functions
    criterion_ne = NucleiEncapsulationLoss(config.training_params.ne_weight, device)
    criterion_os = Oversegmentation(config.training_params.os_weight, device)
    criterion_cc = CellCallingLoss(config.training_params.cc_weight, device)
    criterion_ov = OverlapLoss(config.training_params.ov_weight, device)
    criterion_pn = PosNegMarkerLoss(
        config.training_params.pos_weight,
        config.training_params.neg_weight,
        device,
    )
    
    # 
    shear_weight = getattr(config.training_params, "shear_weight", 1) 
    criterion_shear = ShearStrainEnergyLoss(shear_weight, device)

    # 
    laplace_weight = getattr(config.training_params, "laplace_weight", 1)
    criterion_laplace = MechanicalLaplaceLoss(laplace_weight, device)

    # Optimiser
    if config.training_params.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(
            list(model.parameters()) + list(boundary_aspp.parameters()),
            lr=config.training_params.learning_rate,
            weight_decay=1e-8,
        )
    elif config.training_params.optimizer == "adam":
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(boundary_aspp.parameters()),
            lr=config.training_params.learning_rate,
            betas=(config.training_params.beta1, config.training_params.beta2),
            weight_decay=config.training_params.weight_decay,
        )
    else:
        sys.exit("Select optimiser from rmsprop or adam")

    global_step = 0

    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    lf = (
        lambda x: (
            ((1 + math.cos(x * math.pi / config.training_params.total_epochs)) / 2)
            ** 1.0
        )
        * 0.95
        + 0.05
    )  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    scheduler.last_epoch = global_step

    # Starting epoch
    if resume_epoch is not None:
        initial_epoch = resume_epoch
    else:
        initial_epoch = 0

    # Restore saved model
    if resume_epoch is not None:
        load_path = (
            experiment_path
            + "/"
            + config.experiment_dirs.model_dir
            + "/epoch_%d_step_%d.pth" % (resume_epoch, resume_step)
        )
        checkpoint = torch.load(load_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        boundary_aspp.load_state_dict(checkpoint["boundary_aspp_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        assert epoch == resume_epoch
        print("Resume training, successfully loaded " + load_path)

    logging.info("Begin training")

    model = model.train()

    lrs = []

    for epoch in range(initial_epoch, config.training_params.total_epochs):
        cur_lr = optimizer.param_groups[0]["lr"]
        print("\nEpoch =", (epoch + 1), " lr =", cur_lr)

        # 
        for step_epoch, (
            batch_x313,
            batch_n,
            batch_sa,
            batch_pos,
            batch_neg,
            coords_h1,
            coords_w1,
            nucl_aug,
            expr_aug_sum,
        ) in enumerate(train_loader):
            # Permute channels axis to batch axis
            # torch.Size([1, patch_size, patch_size, 313, n_cells]) to [n_cells, 313, patch_size, patch_size]
            batch_x313 = batch_x313[0, :, :, :, :].permute(3, 2, 0, 1)
            batch_sa = batch_sa.permute(3, 0, 1, 2)
            batch_pos = batch_pos.permute(3, 0, 1, 2)
            batch_neg = batch_neg.permute(3, 0, 1, 2)
            batch_n = batch_n.permute(3, 0, 1, 2)
            
            if batch_x313.shape[0] == 0:
                if (step_epoch % model_freq) == 0:
                    save_path = (
                        experiment_path
                        + "/"
                        + config.experiment_dirs.model_dir
                        + "/epoch_%d_step_%d.pth" % (epoch + 1, step_epoch)
                    )
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "model_state_dict": model.state_dict(),
                            "boundary_aspp_state_dict": boundary_aspp.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                        },
                        save_path,
                    )
                    logging.info("Model saved: %s" % save_path)
                continue

            # Transfer to GPU
            batch_x313 = batch_x313.to(device)
            batch_sa = batch_sa.to(device)
            batch_pos = batch_pos.to(device)
            batch_neg = batch_neg.to(device)
            batch_n = batch_n.to(device)

            optimizer.zero_grad()

            seg_pred = model(batch_x313)

            # Compute basic losses
            loss_ne = criterion_ne(seg_pred, batch_n)
            loss_os = criterion_os(seg_pred, batch_n)
            loss_cc = criterion_cc(seg_pred, batch_sa)
            loss_ov = criterion_ov(seg_pred, batch_n)
            loss_pn = criterion_pn(seg_pred, batch_pos, batch_neg)
            
            shear_loss_map = criterion_shear(seg_pred, reduction="none")   #loss map1
            laplace_loss_map = criterion_laplace(seg_pred, reduction="none")   #loss map2

         #   mechanical_weight = make_transcript_density_weight(
         #       expr_aug_sum,
         #       kernel_size=15,
          #      lambda_min=0.08,
         #       lambda_max=0.12,
          #  ).to(device)

           # mechanical_weight = mechanical_weight.expand(
           #     seg_pred.shape[0],
           #     -1,
           #     -1,
           #     -1
           # )

    
            mechanical_weight = make_boundary_weight(
                seg_pred,
                boundary_aspp,
                lambda_min=0.08,
                lambda_max=0.12,
            )
    
            if global_step % config.training_params.sample_freq == 0:
                print(
                    "[mechanical_weight] shape=%s min=%.6f max=%.6f mean=%.6f std=%.6f"
                    % (
                        tuple(mechanical_weight.shape),
                        mechanical_weight.min().item(),
                        mechanical_weight.max().item(),
                        mechanical_weight.mean().item(),
                        mechanical_weight.std().item(),
                    )
                )

            loss_shear = (shear_loss_map * mechanical_weight).mean()  #
            loss_laplace = (laplace_loss_map * mechanical_weight).mean()

            loss_ne = loss_ne.squeeze()
            loss_os = loss_os.squeeze()
            loss_cc = loss_cc.squeeze()
            loss_ov = loss_ov.squeeze()
            loss_pn = loss_pn.squeeze()
            loss_shear = loss_shear.squeeze()    # 
            loss_laplace = loss_laplace.squeeze() # 

            # 
            loss = loss_ne + loss_os + loss_cc + loss_ov + loss_pn + loss_shear + loss_laplace

            # Optimisation
            loss.backward()
            optimizer.step()

            step_train_loss = loss.detach().cpu().numpy()

            if (global_step % config.training_params.sample_freq) == 0:
                coords_h1 = coords_h1.detach().cpu().squeeze().numpy()
                coords_w1 = coords_w1.detach().cpu().squeeze().numpy()
                sample_seg = seg_pred.detach().cpu().numpy()
                sample_n = nucl_aug.detach().cpu().numpy()
                sample_sa = batch_sa.detach().cpu().numpy()
                sample_expr = expr_aug_sum.detach().cpu().numpy()
                patch_fp = (
                    experiment_path
                    + "/"
                    + config.experiment_dirs.samples_dir
                    + "/epoch_%d_%d_%d_%d.png"
                    % (epoch + 1, step_epoch, coords_h1, coords_w1)
                )

                save_fig_outputs(sample_seg, sample_n, sample_sa, sample_expr, patch_fp)

                print(
                    "Epoch[{}/{}], Step[{}], Loss:{:.4f}".format(
                        epoch + 1,
                        config.training_params.total_epochs,
                        step_epoch,
                        step_train_loss,
                    )
                )

            # Save model
            if (step_epoch % model_freq) == 0:
                save_path = (
                    experiment_path
                    + "/"
                    + config.experiment_dirs.model_dir
                    + "/epoch_%d_step_%d.pth" % (epoch + 1, step_epoch)
                )
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "boundary_aspp_state_dict": boundary_aspp.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    save_path,
                )
                logging.info("Model saved: %s" % save_path)

            global_step += 1

        # Update and append current LR
        scheduler.step()
        lrs.append(cur_lr)

    logging.info("Training finished")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--config_dir", type=str, help="path to config")

    args = parser.parse_args()
    config = load_config(args.config_dir)

    train(config)