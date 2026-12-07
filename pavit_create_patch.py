import foolbox as fb
from foolbox.attacks import LinfPGD, L2PGD, L1PGD, MIFGSM, FGM, FGSM, L2DeepFoolAttack, LinfDeepFoolAttack, L2DeepFoolAttack, L1FastGradientAttack, L1MomentumIterativeFastGradientMethod, LinfBasicIterativeAttack
from foolbox import distances
from torchvision.utils import save_image
from torchvision import transforms
from PIL import Image, ExifTags #for image rotation based on EXIF
from torchvision.models import vit_b_16, ViT_B_16_Weights, swin_b, Swin_B_Weights, swin_v2_b, Swin_V2_B_Weights, maxvit_t, MaxVit_T_Weights
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as Tfunc
# import timm
import json
import os
import gc
from tqdm import tqdm
import random 
from captum.attr import IntegratedGradients
from captum.attr import GradientShap
from captum.attr import LRP
from captum.attr import Occlusion
from captum.attr import InputXGradient
from captum.attr import NoiseTunnel
from captum.attr import visualization as viz
from captum.attr._utils.lrp_rules import EpsilonRule, GammaRule, Alpha1_Beta0_Rule
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")  

ATTACK_SOURCE = 'ensemble'  # Options: 'solo', 'ensemble'
# Options:
# 'solo'
# 'ensemble'
TESTNAME = "test5"  # Used in output folder naming

PATCH_SIZE = 40
PATCH_POSITION = "center"  # Options: 'corners', 'center'
TV_BETA = 1.0
TV_LAMBDA = 0.001
RESIZE_FACTOR = 0.5
ROOT = 'images'
BATCH_SIZE = 10 #need to adjust based on gpu memory, cant load too many images at once otherwise out of memory error
TARGET_CLASS_ID = 919 #street sign imagenet1k
SAMPLE_SIZE = 200  #200 random images
random.seed(30) #reproducable seed

set_of_images = 'list_benign_images.json'


model_types = {
    'MaxViT_T': (maxvit_t, MaxVit_T_Weights, 224, 224, 'BICUBIC'),
    'ViT_B_16': (vit_b_16, ViT_B_16_Weights,  256, 224, 'BILINEAR'),
    'Swin_B': (swin_b, Swin_B_Weights,  238, 224, 'BICUBIC'),
}

current_test_model = 'MaxViT_T'

num_random_EOT = 3 #number of random transformations to apply in EOT
random_step_avg = 5 #number of random transforms to average per step

normalize_means = [0.485, 0.456, 0.406]
normalize_stds = [0.229, 0.224, 0.225]

def prepare_batch_from_json(json_batch, norm=1):
    paths = [item['path'] for item in json_batch]
    return prepare_batch(paths, norm=norm)


class EnsembleWrapper(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        # PyTorch ModuleList properly registers the models so gradients flow
        self.models = torch.nn.ModuleList(models) 
        self.normalize = transforms.Normalize(mean=normalize_means, std=normalize_stds)
    def forward(self, x):
        # 1. Get the logits from the first model
        normalized_x = self.normalize(x) #normalize once at the start since all models expect normalized inputs

        ensemble_logits = self.models[0](normalized_x)
        
        # 2. Add the logits from the remaining models
        for i in range(1, len(self.models)):
            ensemble_logits += self.models[i](normalized_x)
            
        # 3. Average them
        ensemble_logits = ensemble_logits / len(self.models)
        
        return ensemble_logits
    def get_individual_logits(self, x):
        """
        Diagnostic only.

        Returns the logits of every ensemble member BEFORE averaging.
        The input x must be unnormalized [0, 1], exactly like the input
        normally passed to EnsembleWrapper.
        """

        normalized_x = self.normalize(x)

        logits = []

        for model in self.models:
            logits.append(model(normalized_x))

        return logits
def inspect_ensemble_logits(
    ensemble_model,
    json_file_path,
    batch_size=10
):
    """
    Measures the raw logit scale of each surrogate model before
    ensemble averaging.

    Statistics collected:
        - Ground-truth class logit
        - Largest non-ground-truth logit
        - Classification margin
        - Mean absolute logit
        - Logit standard deviation
        - L2 norm of the full logit vector
        - Maximum absolute logit
    """

    import json
    import numpy as np

    model_names = [
        "ViT_B_16",
        "Swin_B",
        "MaxViT_T"
    ]

    stats = {
        name: {
            "true_logit": [],
            "max_other_logit": [],
            "margin": [],
            "mean_abs_logit": [],
            "std_logit": [],
            "l2_logit": [],
            "max_abs_logit": []
        }
        for name in model_names
    }


    # -----------------------------------------------
    # Load JSON
    # -----------------------------------------------

    with open(json_file_path, 'r') as f:
        image_entries = json.load(f)

    print(
        f"\nInspecting logits on "
        f"{len(image_entries)} images..."
    )


    # -----------------------------------------------
    # Process dataset
    # -----------------------------------------------

    for start in range(
        0,
        len(image_entries),
        batch_size
    ):

        json_batch = image_entries[
            start:start + batch_size
        ]

        # IMPORTANT:
        # norm=0 because EnsembleWrapper performs normalization.
        batch = prepare_batch_from_json(
            json_batch,
            norm=0
        )

        labels = torch.tensor(
            [
                item["label_index"]
                for item in json_batch
            ],
            device=device
        )


        with torch.no_grad():

            individual_logits = (
                ensemble_model.get_individual_logits(batch)
            )


        # -------------------------------------------
        # Analyze each model separately
        # -------------------------------------------

        for model_name, logits in zip(
            model_names,
            individual_logits
        ):

            for i in range(logits.shape[0]):

                y = labels[i].item()

                sample_logits = logits[i]

                # Ground-truth logit
                true_logit = (
                    sample_logits[y].item()
                )


                # Highest incorrect-class logit
                other_logits = sample_logits.clone()
                other_logits[y] = -float("inf")

                max_other_logit = (
                    other_logits.max().item()
                )


                # Classification margin
                margin = (
                    true_logit
                    -
                    max_other_logit
                )


                # Logit scale statistics
                mean_abs_logit = (
                    sample_logits.abs().mean().item()
                )

                std_logit = (
                    sample_logits.std().item()
                )

                l2_logit = (
                    torch.norm(
                        sample_logits,
                        p=2
                    ).item()
                )

                max_abs_logit = (
                    sample_logits.abs().max().item()
                )


                # Store
                stats[model_name]["true_logit"].append(
                    true_logit
                )

                stats[model_name]["max_other_logit"].append(
                    max_other_logit
                )

                stats[model_name]["margin"].append(
                    margin
                )

                stats[model_name]["mean_abs_logit"].append(
                    mean_abs_logit
                )

                stats[model_name]["std_logit"].append(
                    std_logit
                )

                stats[model_name]["l2_logit"].append(
                    l2_logit
                )

                stats[model_name]["max_abs_logit"].append(
                    max_abs_logit
                )


    # -----------------------------------------------
    # Print aggregated results
    # -----------------------------------------------

    print("\n")
    print("=" * 90)
    print("ENSEMBLE LOGIT DIAGNOSTIC")
    print("=" * 90)


    for model_name in model_names:

        print(f"\n{model_name}")
        print("-" * 60)

        for metric, values in stats[model_name].items():

            values = np.array(values)

            print(
                f"{metric:22s} "
                f"mean = {values.mean():9.4f}   "
                f"std = {values.std():9.4f}   "
                f"min = {values.min():9.4f}   "
                f"max = {values.max():9.4f}"
            )


    return stats

class EOTDiverseInputWrapperParallel(torch.nn.Module):
    def __init__(self, model, prob=0.5, random_EOT=3, eot_samples=5):
        super().__init__()
        self.model = model
        self.prob = prob
        self.random_EOT = random_EOT
        self.eot_samples = eot_samples 
        self.normalize = transforms.Normalize(mean=normalize_means, std=normalize_stds)
        
    def forward(self, x):
        # We only need EOT to average out gradients during the attack generation
        if not x.requires_grad: 
            return self.model(x)

        B, C, H, W = x.shape
        x_repeated = x.repeat_interleave(self.eot_samples, dim=0) # Shape: [B * eot_samples, C, H, W]
        transformed_tensors = []

        for i in range(B * self.eot_samples):
            single_img = x_repeated[i:i+1] # Isolate single image
            
            if torch.rand(1).item() < self.prob:
                active_eot_steps = torch.randperm(5)[:self.random_EOT].tolist()
                
                # ... [PASTE ALL YOUR EOT IF-STATEMENTS (0 through 4) HERE] ...
                # Be sure to apply them to 'single_img' and NOT 'x'
                if 0 in active_eot_steps:
                #EOT additive Lightening and Darkening
                    brightness_mult = 1
                    #in paper its between -0.05 and 0.05 which is roughly 25 pixel values
                    brightness_add = (torch.rand(1).item() * 0.1) - 0.05 #these are -0.15 to 0.15 for 3D case
                    #brightness_mult = (torch.rand(1).item() * 1.5) + 0.5 #between 0.5 and 2.0  #remove the multiplicative part for now.
                    single_img = single_img * brightness_mult+ brightness_add   

                    single_img = torch.clamp(single_img, 0.0, 1.0) # in case we are out of bounds
            
                if 1 in active_eot_steps:
                    color_mult = 1
                    #EOT per-channel color inaccuracy to model printing error (additive and multiplicative)
                    color_add = (torch.rand((1, C, 1, 1)).to(x.device) * 0.3) - 0.15 #between -0.15 and 0.15 per channel
                    #color_mult = (torch.rand((1,C,1,1)).to(x.device)*0.6) + 0.7 # between 0.7 and 1.3 per channel  #removed the multiplicative part for now
                    single_img = single_img*color_mult + color_add #(1, C, 1, 1) generates different randoms for each channel
                    single_img = torch.clamp(single_img, 0.0, 1.0) 

                if 2 in active_eot_steps:

                #Gaussian blur with random kernel size and sigma
                    kernel_size = torch.randint(1,4, (1,)).item()*2 + 1 #3,5,7 kernel sizes
                    sigma = torch.rand(1).item() + 0.1 #sigma between 0.1 and 1.1
                    single_img = Tfunc.gaussian_blur(single_img, kernel_size=kernel_size, sigma=sigma)


                if 3 in active_eot_steps:
                #EOT gaussian noise
                #standar deviation between 0.0 and 0.1

                    stdev = torch.rand(1).item() * 0.1
                    noise = torch.rand_like(single_img) * stdev 
                    single_img = single_img + noise
                    single_img = torch.clamp(single_img, 0.0, 1.0) 

                if 4 in active_eot_steps:
                #EOT Random Rotation between -22.5 and +22.5 degrees
                    angle = (torch.rand(1).item()*45) - 22.5
                    single_img = Tfunc.rotate(single_img, angle, interpolation=Tfunc.InterpolationMode.BILINEAR) #bilinear here as well
                    
                # Resize and Pad
                rnd = torch.randint(
                    int(H * RESIZE_FACTOR),
                    H + 1,
                    (1,)
                ).item()
                rescaled = F.interpolate(single_img, size=(rnd, rnd), mode='bilinear')
                
                h_rem = H - rnd
                w_rem = W - rnd
                pad_top = torch.randint(0, h_rem + 1, (1,)).item()
                pad_bottom = h_rem - pad_top
                pad_left = torch.randint(0, w_rem + 1, (1,)).item()
                pad_right = w_rem - pad_left
                
                padded = F.pad(rescaled, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
                transformed_tensors.append(padded)
            else:
                transformed_tensors.append(single_img)

        # Batch process all EOT samples for massive speedup
        x_batch = torch.cat(transformed_tensors, dim=0)
        logits = self.model(x_batch)
        
        # Reshape to [Batch, EOT_Samples, Classes] and average across EOT samples
        averaged_logits = logits.view(B, self.eot_samples, -1).mean(dim=1)
        return averaged_logits

class EOTDiverseInputWrapper(torch.nn.Module):
    def __init__(self, model, prob=0.5, random_EOT = 3):
        super().__init__()
        self.model = model
        self.prob = prob
        self.random_EOT = random_EOT
        self.normalize = transforms.Normalize(mean=normalize_means, std=normalize_stds)
        
    def forward(self, x):

        if torch.rand(1).item() < self.prob: #we do only random padding and random resizing
            
            N, C, H, W = x.shape

            if (self.random_EOT > 0):
                active_eot_steps = torch.randperm(5)[:self.random_EOT].tolist() #make a list of random_EOT number of random indices from 0 to 5
            else:
                active_eot_steps = []

            if 0 in active_eot_steps:
                #EOT additive Lightening and Darkening
                brightness_mult = 1
                #in paper its between -0.05 and 0.05 which is roughly 25 pixel values
                brightness_add = (torch.rand(1).item() * 0.1) - 0.05 #these are -0.15 to 0.15 for 3D case
                #brightness_mult = (torch.rand(1).item() * 1.5) + 0.5 #between 0.5 and 2.0  #remove the multiplicative part for now.
                x = x * brightness_mult+ brightness_add   

                x = torch.clamp(x, 0.0, 1.0) # in case we are out of bounds
            
            if 1 in active_eot_steps:
                color_mult = 1
                #EOT per-channel color inaccuracy to model printing error (additive and multiplicative)
                color_add = (torch.rand((1, C, 1, 1)).to(x.device) * 0.3) - 0.15 #between -0.15 and 0.15 per channel
                #color_mult = (torch.rand((1,C,1,1)).to(x.device)*0.6) + 0.7 # between 0.7 and 1.3 per channel  #removed the multiplicative part for now
                x = x*color_mult + color_add #(1, C, 1, 1) generates different randoms for each channel
                x = torch.clamp(x, 0.0, 1.0) 

            if 2 in active_eot_steps:

                #Gaussian blur with random kernel size and sigma
                kernel_size = torch.randint(1,4, (1,)).item()*2 + 1 #3,5,7 kernel sizes
                sigma = torch.rand(1).item() + 0.1 #sigma between 0.1 and 1.1
                x = Tfunc.gaussian_blur(x, kernel_size=kernel_size, sigma=sigma)


            if 3 in active_eot_steps:
                #EOT gaussian noise
                #standar deviation between 0.0 and 0.1

                stdev = torch.rand(1).item() * 0.1
                noise = torch.rand_like(x) * stdev 
                x = x + noise
                x = torch.clamp(x, 0.0, 1.0) 

            if 4 in active_eot_steps:
                #EOT Random Rotation between -22.5 and +22.5 degrees
                angle = (torch.rand(1).item()*45) - 22.5
                x = Tfunc.rotate(x, angle, interpolation=Tfunc.InterpolationMode.BILINEAR) #bilinear here as well

            # The paper picks a size between image_width and image_resize (roughly 90% to 100%)
            resize_factor = 0.9 
            rnd = torch.randint(int(H * resize_factor), H + 1, (1,)).item()
            
            # Resize forces it to be square [rnd, rnd] matching the snippet
            rescaled = F.interpolate(x, size=(rnd, rnd), mode='bilinear')  #the paper uses nearest neighbor for upscaling but bilinear should be fine
            
            #Calculate remaining space
            h_rem = H - rnd
            w_rem = W - rnd
            
            # Random #2: Top Padding
            pad_top = torch.randint(0, h_rem + 1, (1,)).item()
            pad_bottom = h_rem - pad_top
            
            # Random #3: Left Padding
            pad_left = torch.randint(0, w_rem + 1, (1,)).item()
            pad_right = w_rem - pad_left
            
            # Apply padding
            padded = F.pad(rescaled, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
            return self.model(self.normalize(padded)) #normalize here
            
        else:
            return self.model(self.normalize(x))   #normalize the clean image as well since we are not doing preprocessign in foolbox

class MaskWrapper(torch.nn.Module):
    def __init__(self, model, clean_batch, mask, patch_coords, block_size=3):
        super().__init__()
        self.model = model
        self.clean_batch = clean_batch.detach()
        self.mask = mask.to(clean_batch.device)
        self.block_size = block_size
        self.patch_coords = patch_coords 

    def forward(self, x):
        background = self.clean_batch * (1 - self.mask)
        patch_pixels = x * self.mask
        
        # Create a clone to safely insert the blocky patches into
        final_patch_pixels = patch_pixels.clone()

        for (y1, y2, x1, x2) in self.patch_coords:
            patch = patch_pixels[:, :, y1:y2, x1:x2]
            
            pooled_patch = F.avg_pool2d(patch, kernel_size=self.block_size, stride=self.block_size)
            blocky_patch = F.interpolate(pooled_patch, scale_factor=self.block_size, mode='nearest')
            
            final_patch_pixels[:, :, y1:y2, x1:x2] = blocky_patch

        constrained_adv = background + final_patch_pixels 
        return self.model(constrained_adv)

class MaskWrapper_Blur(torch.nn.Module):
    def __init__(self, model, clean_batch, mask, patch_coords, kernel_size=11, sigma=3.0):
        super().__init__()
        self.model = model
        self.clean_batch = clean_batch.detach()
        self.mask = mask.to(clean_batch.device)
        self.patch_coords = patch_coords
        
        self.kernel_size = kernel_size 
        self.sigma = sigma             

    def forward(self, x):
        background = self.clean_batch * (1 - self.mask)
        patch_pixels = x * self.mask
        
        final_patch_pixels = patch_pixels.clone()

        for (y1, y2, x1, x2) in self.patch_coords:
            patch = patch_pixels[:, :, y1:y2, x1:x2]
            blurred_patch = Tfunc.gaussian_blur(patch, kernel_size=[self.kernel_size, self.kernel_size], sigma=[self.sigma, self.sigma])
            final_patch_pixels[:, :, y1:y2, x1:x2] = blurred_patch

        constrained_adv = background + final_patch_pixels 
        return self.model(constrained_adv)

class MaskWrapper_TV(torch.nn.Module):
    def __init__(self, model, clean_batch, mask, patch_coords, lambda_tv=0.01, beta=2.0):
        super().__init__()
        self.model = model
        self.clean_batch = clean_batch.detach()
        self.mask = mask.to(clean_batch.device)
        self.patch_coords = patch_coords
        
        # TV Norm Hyperparameters
        self.lambda_tv = lambda_tv 
        self.beta = beta

    def forward(self, x):
        # 1. Zero out the hole where the patch goes in the clean image
        background = self.clean_batch * (1 - self.mask)
        
        # 2. Extract only the patch pixels from x (Foolbox's raw output)
        patch_pixels = x * self.mask 

        # --- THE TV NORM PENALTY HOOK ---
        if x.requires_grad:
            # Extract and store the current absolute patches so we can calculate TV
            patches_info = []
            for (y1, y2, x1, x2) in self.patch_coords:
                patch = patch_pixels[:, :, y1:y2, x1:x2].clone().detach()
                patches_info.append((y1, y2, x1, x2, patch))
            
            x.register_hook(lambda grad: self._apply_tv_gradient(grad, patches_info))

        # 3. Combine them to form the overriding patch
        constrained_adv = background + patch_pixels 
        return self.model(constrained_adv)

    def _apply_tv_gradient(self, grad, patches_info):
        modified_grad = grad.clone()
        
        for (y1, y2, x1, x2, patch) in patches_info:
            with torch.enable_grad(): 
                patch_var = patch.requires_grad_(True)
                
                diff_y = patch_var[:, :, 1:, :] - patch_var[:, :, :-1, :]
                diff_x = patch_var[:, :, :, 1:] - patch_var[:, :, :, :-1]
                
                diff_y_sq = torch.nn.functional.pad(diff_y, (0, 0, 0, 1))**2
                diff_x_sq = torch.nn.functional.pad(diff_x, (0, 1, 0, 0))**2
                
                if self.beta == 2.0:
                    tv = torch.sum(diff_y_sq + diff_x_sq)
                else:
                    tv = torch.sum((diff_y_sq + diff_x_sq + 1e-8)**(self.beta / 2.0))
                
                tv_grad = torch.autograd.grad(tv, patch_var)[0]
            
            modified_grad[:, :, y1:y2, x1:x2] -= self.lambda_tv * tv_grad
            
        return modified_grad

def format_param(value):
    """
    Makes float values safe/readable in folder names.

    Examples:
        0.001 -> 0p001
        0.5   -> 0p5
        1.0   -> 1p0
    """
    return str(value).replace('.', 'p')

def get_experiment_name():
    return (
        f"2x_{ATTACK_SOURCE}_"
        f"EOTtv_"
        f"lambda{format_param(TV_LAMBDA)}_"
        f"{PATCH_SIZE}px_"
        f"resize{format_param(RESIZE_FACTOR)}_"
        f"beta{format_param(TV_BETA)}_"
        f"{PATCH_POSITION}"
        f"_{TESTNAME}"
    )


def inspect_patch_gradients(
    ensemble_model,
    json_file_path,
    patch_size=40,
    batch_size=10
):
    """
    Compare the input gradients produced by each surrogate model,
    restricted to the adversarial patch region.

    Measures:
        - mean absolute patch gradient (L1 mean)
        - patch gradient L2 norm
        - patch gradient L-infinity norm
        - pairwise cosine similarity between patch gradients
    """

    import json
    import numpy as np
    import torch.nn.functional as F

    model_names = [
        "ViT_B_16",
        "Swin_B",
        "MaxViT_T"
    ]

    gradient_stats = {
        name: {
            "l1_mean": [],
            "l2": [],
            "linf": []
        }
        for name in model_names
    }

    cosine_stats = {
        "ViT_B_16_vs_Swin_B": [],
        "ViT_B_16_vs_MaxViT_T": [],
        "Swin_B_vs_MaxViT_T": []
    }


    # --------------------------------------------------
    # Load JSON
    # --------------------------------------------------

    with open(json_file_path, 'r') as f:
        image_entries = json.load(f)

    print(
        f"\nInspecting patch gradients on "
        f"{len(image_entries)} images..."
    )


    valid_images = 0
    skipped_images = 0


    # --------------------------------------------------
    # Process batches
    # --------------------------------------------------

    for start in range(
        0,
        len(image_entries),
        batch_size
    ):

        json_batch = image_entries[
            start:start + batch_size
        ]

        # IMPORTANT:
        # norm=0 because EnsembleWrapper normalization
        # is reused below.
        batch = prepare_batch_from_json(
            json_batch,
            norm=0
        )

        labels = torch.tensor(
            [
                item["label_index"]
                for item in json_batch
            ],
            dtype=torch.long,
            device=device
        )


        B, C, H, W = batch.shape

        # Use the EXACT same patch mask as the attack
        mask, _ = generate_mask(
            (H, W),
            patch_size,
            device
        )

        # Shape:
        # [1,1,H,W] -> broadcasts over B and RGB channels
        mask_rgb = mask.expand(
            B,
            C,
            H,
            W
        )


        # --------------------------------------------------
        # First check classification correctness
        # --------------------------------------------------

        with torch.no_grad():

            normalized_batch = (
                ensemble_model.normalize(batch)
            )

            predictions = []

            for model in ensemble_model.models:

                logits = model(normalized_batch)

                preds = torch.argmax(
                    logits,
                    dim=1
                )

                predictions.append(preds)


        # Only analyze images correctly classified by
        # all three surrogate models.
        common_correct = torch.ones(
            B,
            dtype=torch.bool,
            device=device
        )

        for preds in predictions:
            common_correct &= (preds == labels)


        valid_indices = torch.where(
            common_correct
        )[0]


        skipped_images += (
            B - len(valid_indices)
        )

        if len(valid_indices) == 0:
            continue


        # Restrict batch to common-correct samples
        valid_batch = batch[valid_indices]
        valid_labels = labels[valid_indices]

        valid_mask = mask.expand(
            len(valid_indices),
            C,
            H,
            W
        )

        valid_images += len(valid_indices)


        # --------------------------------------------------
        # Calculate one gradient per model
        # --------------------------------------------------

        model_gradients = []


        for model_name, model in zip(
            model_names,
            ensemble_model.models
        ):

            # Each model receives its own fresh computation graph
            x = (
                valid_batch
                .clone()
                .detach()
                .requires_grad_(True)
            )


            # Same normalization used by the actual ensemble
            normalized_x = (
                ensemble_model.normalize(x)
            )


            logits = model(normalized_x)


            # Standard untargeted classification loss
            loss = F.cross_entropy(
                logits,
                valid_labels
            )


            # Compute gradient ONLY w.r.t. input.
            # This avoids unnecessarily storing parameter gradients.
            grad = torch.autograd.grad(
                loss,
                x,
                retain_graph=False,
                create_graph=False
            )[0]


            # Restrict gradient to the two adversarial patches
            masked_grad = (
                grad * valid_mask
            )


            model_gradients.append(
                masked_grad.detach()
            )


            # ----------------------------------------------
            # Gradient norms PER IMAGE
            # ----------------------------------------------

            flat_grad = masked_grad.reshape(
                masked_grad.shape[0],
                -1
            )


            # Number of modifiable RGB values
            num_patch_values = (
                valid_mask[0].sum().item()
            )


            l1_mean = (
                flat_grad.abs().sum(dim=1)
                /
                num_patch_values
            )

            l2 = torch.norm(
                flat_grad,
                p=2,
                dim=1
            )

            linf = (
                flat_grad.abs().max(
                    dim=1
                ).values
            )


            gradient_stats[
                model_name
            ]["l1_mean"].extend(
                l1_mean.detach().cpu().tolist()
            )

            gradient_stats[
                model_name
            ]["l2"].extend(
                l2.detach().cpu().tolist()
            )

            gradient_stats[
                model_name
            ]["linf"].extend(
                linf.detach().cpu().tolist()
            )


        # --------------------------------------------------
        # Pairwise cosine similarity
        # --------------------------------------------------

        vit_grad = model_gradients[0].reshape(
            len(valid_indices),
            -1
        )

        swin_grad = model_gradients[1].reshape(
            len(valid_indices),
            -1
        )

        maxvit_grad = model_gradients[2].reshape(
            len(valid_indices),
            -1
        )


        vit_swin_cos = F.cosine_similarity(
            vit_grad,
            swin_grad,
            dim=1,
            eps=1e-8
        )

        vit_maxvit_cos = F.cosine_similarity(
            vit_grad,
            maxvit_grad,
            dim=1,
            eps=1e-8
        )

        swin_maxvit_cos = F.cosine_similarity(
            swin_grad,
            maxvit_grad,
            dim=1,
            eps=1e-8
        )


        cosine_stats[
            "ViT_B_16_vs_Swin_B"
        ].extend(
            vit_swin_cos.detach().cpu().tolist()
        )

        cosine_stats[
            "ViT_B_16_vs_MaxViT_T"
        ].extend(
            vit_maxvit_cos.detach().cpu().tolist()
        )

        cosine_stats[
            "Swin_B_vs_MaxViT_T"
        ].extend(
            swin_maxvit_cos.detach().cpu().tolist()
        )


    # ==================================================
    # PRINT RESULTS
    # ==================================================

    print("\n")
    print("=" * 90)
    print("PATCH GRADIENT DIAGNOSTIC")
    print("=" * 90)

    print(
        f"\nValid common-correct images: "
        f"{valid_images}"
    )

    print(
        f"Skipped images: "
        f"{skipped_images}"
    )


    # --------------------------------------------------
    # Gradient magnitude statistics
    # --------------------------------------------------

    print("\n")
    print("=" * 90)
    print("PATCH GRADIENT MAGNITUDES")
    print("=" * 90)


    for model_name in model_names:

        print(f"\n{model_name}")
        print("-" * 60)

        for metric, values in (
            gradient_stats[model_name].items()
        ):

            values = np.array(values)

            print(
                f"{metric:15s} "
                f"mean = {values.mean():12.8f}   "
                f"std = {values.std():12.8f}   "
                f"min = {values.min():12.8f}   "
                f"max = {values.max():12.8f}"
            )


    # --------------------------------------------------
    # Gradient direction statistics
    # --------------------------------------------------

    print("\n")
    print("=" * 90)
    print("PAIRWISE PATCH-GRADIENT COSINE SIMILARITY")
    print("=" * 90)


    for pair_name, values in cosine_stats.items():

        values = np.array(values)

        print(
            f"\n{pair_name}"
        )

        print(
            f"mean = {values.mean():9.5f}   "
            f"std = {values.std():9.5f}   "
            f"min = {values.min():9.5f}   "
            f"max = {values.max():9.5f}"
        )


    return gradient_stats, cosine_stats
    
def generate_mask(image_shape, patch_size, device): 
    H,W = image_shape
    mask = torch.zeros((1, 1, H, W), device=device) 
    patch_coords = [] # Store coordinates here


    if PATCH_POSITION == "center":

        starting_x = (W//2) - patch_size


        # sticker1 
        mask[0,0, starting_x+patch_size+1:starting_x+2*patch_size+1, starting_x+patch_size+1:starting_x+2*patch_size+1] = 1
        patch_coords.append((starting_x+patch_size+1, starting_x+2*patch_size+1, starting_x+patch_size+1, starting_x+2*patch_size+1)) # (y1, y2, x1, x2)
        
        # sticker2 
        mask[0,0, starting_x:starting_x+patch_size, starting_x:starting_x+patch_size] = 1
        patch_coords.append((starting_x, starting_x+patch_size, starting_x, starting_x+patch_size)) # (y1, y2, x1, x2)
    elif PATCH_POSITION == "corners":
        y1, y2 = 40, 40+patch_size
        x1, x2 = 45, 45+patch_size

        mask[0, 0, y1:y2, x1:x2] = 1
        patch_coords.append((y1, y2, x1, x2))

        # Bottom-right
        y1, y2 = 140, 140+patch_size
        x1, x2 = 140, 140+patch_size

        mask[0, 0, y1:y2, x1:x2] = 1
        patch_coords.append((y1, y2, x1, x2))

    return mask, patch_coords #return the coordinates as well for later use in the blockiness function

def generate_dynamic_mask(model, clean_batch, labels, mask_size=(40,40)):
    model.eval()
    integrated_gradients = IntegratedGradients(model)

    noise_tunnel = NoiseTunnel(integrated_gradients)

    baseline = torch.zeros_like(clean_batch) #since we are doing it on a batch need to create a same shaped baseline batch with black images

    attributions = noise_tunnel.attribute(
        clean_batch, 
        nt_samples=5,           # 5 noisy samples documentation uses 10
        nt_type='smoothgrad_sq', 
        target=labels,
        n_steps=20,             # 20 steps for IG documentation uses 200 but it takes too long
        baselines=baseline,
        internal_batch_size=2   #process two images at a time or we run out of memory fast
    )  # returns a tensor with [Batch_Size, Channels, Height, Width] dimensions, we only care about the spatial saliency for the mask generation so we sum up the color channel values

    h_m, w_m = mask_size
    saliency_map = attributions.sum(dim=1, keepdim=True) #keepdim to keep the channel dimension for easier masking later, shape is now [Batch_Size, 1, Height, Width]
    N, _, H, W = saliency_map.shape

    masks = torch.zeros((N, 1, H, W), device=device) #N is the batch size. Ssingle channel mask, we will broadcast it to 3 channels when multiplied with delta 

    #we use AvgPool2d method to find the densest cluster of gradients on the image

    pool = torch.nn.AvgPool2d(kernel_size=(h_m, w_m), stride=1) #requires a 4D tensor
    pooled_saliency = pool(saliency_map)

    for i in range(N):  #generate for each image in the batch
        flat_index = torch.argmax(pooled_saliency[i, 0]) #we take the argmax of the pooled saliency to find the top left corner of the most salient region, we use i,0 because we have a single channel after summing up the color channels
        y = flat_index // pooled_saliency.shape[3] #divide by the width of the pooled saliency to get the row index cuz argmax flattens our 2D tensor
        x = flat_index % pooled_saliency.shape[3]   #modulo by the width of the pooled saliency to get the column index 
        
        masks[i, 0, y : y + h_m, x : x + w_m] = 1.0

    return masks

def generate_dynamic_mask_inputxgrad(model, clean_batch, labels, mask_size=(40,40)):
    model.eval()

    input_x_gradient = InputXGradient(model) #initialize the InputXGradient objec

    attributions = input_x_gradient.attribute(clean_batch, target=labels)

    h_m, w_m = mask_size

    saliency_map = attributions.abs().sum(dim=1, keepdim=True) #take absolute value and sum across color channels to get a single channel saliency map

    N, _, H, W = saliency_map.shape


    masks = torch.zeros((N, 1, H, W), device=device) #N is the batch size. Ssingle channel mask, we will broadcast it to 3 channels when multiplied with delta 

    pool = torch.nn.AvgPool2d(kernel_size=(h_m, w_m), stride=1) #requires a 4D tensor
    pooled_saliency = pool(saliency_map)

    for i in range(N):  #generate for each image in the batch
        flat_index = torch.argmax(pooled_saliency[i, 0]) #we take the argmax of the pooled saliency to find the top left corner of the most salient region, we use i,0 because we have a single channel after summing up the color channels
        y = flat_index // pooled_saliency.shape[3] #divide by the width of the pooled saliency to get the row index cuz argmax flattens our 2D tensor
        x = flat_index % pooled_saliency.shape[3]   #modulo by the width of the pooled saliency to get the column index 
        
        masks[i, 0, y : y + h_m, x : x + w_m] = 1.0

    return masks


def generate_dynamic_mask_occlusion(model, clean_batch, labels, mask_size=(40,40)):
    model.eval()

    occlusion = Occlusion(model)

    window_shape = (3, mask_size[0], mask_size[1]) #testing the same occlusion size as the mask

    strides = (3, mask_size[0]//4, mask_size[1]//4) #stride of 10 pixels by default

    attributions = occlusion.attribute(
        clean_batch,
        strides=strides,
        target=labels,
        sliding_window_shapes=window_shape,
        baselines=0.0 # Replaces the window with pure black (0)
    )

    h_m, w_m = mask_size

    saliency_map = attributions.sum(dim=1, keepdim=True)

    N, _, H, W = saliency_map.shape

    masks = torch.zeros((N, 1, H, W), device=device) #N is the batch size. Ssingle channel mask, we will broadcast it to 3 channels when multiplied with delta 

    pool = torch.nn.AvgPool2d(kernel_size=(h_m, w_m), stride=1) #requires a 4D tensor
    pooled_saliency = pool(saliency_map)

    for i in range(N):  #generate for each image in the batch
        flat_index = torch.argmax(pooled_saliency[i, 0]) #we take the argmax of the pooled saliency to find the top left corner of the most salient region, we use i,0 because we have a single channel after summing up the color channels
        y = flat_index // pooled_saliency.shape[3] #divide by the width of the pooled saliency to get the row index cuz argmax flattens our 2D tensor
        x = flat_index % pooled_saliency.shape[3]   #modulo by the width of the pooled saliency to get the column index 
        
        masks[i, 0, y : y + h_m, x : x + w_m] = 1.0

    return masks

def open_fix_orientation(image_path):  #can be skipped for imagenet images since they are already correctly oriented
    img = Image.open(image_path)

    try:
        exif = img._getexif()
        if exif:
            for orientation in ExifTags.TAGS.keys():
                if ExifTags.TAGS[orientation] == 'Orientation':
                    print(orientation) 
                    break 
            o = exif.get(orientation)
            print(o)
            if o == 3:
                img = img.rotate(180, expand=True)
            elif o == 6:
                img = img.rotate(-90, expand=True)
            elif o == 8:
                img = img.rotate(90, expand=True)
    except (AttributeError, KeyError, IndexError):
        pass
        
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    return img

# image1 = decode_image("original_images/20251119_152112.jpg")
def prepare_image(image_path, norm = 1):   #done on cpu

    resize_size = model_types[current_test_model][2]
    center_crop_size = model_types[current_test_model][3]
    
    if(model_types[current_test_model][4] == 'BILINEAR'):
        interpolation_mode = transforms.InterpolationMode.BILINEAR
    elif (model_types[current_test_model][4] == 'BICUBIC'):
        interpolation_mode = transforms.InterpolationMode.BICUBIC

    preprocess_steps = [
        transforms.Resize(resize_size, interpolation=interpolation_mode),
        transforms.CenterCrop(center_crop_size),
        transforms.ToTensor(),
        # transforms.Normalize(mean=normalize_means, std=normalize_stds) #delegate this to foolbox
    ]

    # image1 = open_fix_orientation(image_path) #save some compute by skipping for imagenet
    image1 = Image.open(image_path)    
    if image1.mode != 'RGB':
        image1 = image1.convert('RGB')
    # image1 = custom_crop_by_filename(image1, image_path)

    if norm: 
        preprocess_steps.append(transforms.Normalize(mean=normalize_means, std=normalize_stds))
    preprocess = transforms.Compose(preprocess_steps)

    image1_prepared = preprocess(image1) 
    return image1_prepared


def classify_image(batch, model, weights):

    with torch.no_grad(): #dont save intermediate steps 
        prediction = model(batch)
        probabilities = torch.nn.functional.softmax(prediction, dim=1)
        

        top_prob, top_class = torch.max(probabilities, 1)
    # print(probabilities,probabilities.shape)
    # predictionLabel = <LabelList>[top_class]
    categories = weights.meta["categories"]
    # print(top_class, top_prob)
    predictionLabels = []
    total_predictions = [] #separate every 10 labels for visibility
    for i in range(top_class.size(0)): #0 to 10 or 40 in case of multiple epsilons 
            class_index = top_class[i].item()
            class_label = categories[class_index]
            predictionLabels.append(class_label)
            if((i+1)%10 == 0):
                total_predictions.append(predictionLabels[i-9:i+1])
    # print(top_prob)
    # print(*total_predictions, sep='\n')

    return top_class

def get_topk_predictions(batch, model, k=2):
    with torch.no_grad():
        prediction = model(batch)
        probabilities = torch.nn.functional.softmax(prediction, dim=1)
        topk_probs, topk_indices = torch.topk(probabilities, k, dim=1)
    return topk_probs, topk_indices

def save_adversarial_images(adv_batch, filenames, target_directory):  #undo normalization on cpu as well
    if not os.path.exists(target_directory):
        os.makedirs(target_directory)

    means_tensor = torch.tensor(normalize_means).view(3, 1, 1).to(device) #reshape for broadcasting
    stds_tensor = torch.tensor(normalize_stds).view(3, 1, 1).to(device)

    denorm_batch = adv_batch * stds_tensor + means_tensor
    denorm_batch = torch.clamp(denorm_batch, 0, 1)

    denorm_batch_cpu = denorm_batch.cpu()

    for i, filename in enumerate(filenames):
        save_name = os.path.splitext(filename)[0] + ".png"
        save_path = os.path.join(target_directory, save_name)
        save_image(denorm_batch_cpu[i], save_path)

def save_isolated_patches(adv_batch, mask_tensor, filenames, target_directory):
    if not os.path.exists(target_directory):
        os.makedirs(target_directory)

    # Denormalize identically to your other save function
    means_tensor = torch.tensor(normalize_means).view(3, 1, 1).to(device)
    stds_tensor = torch.tensor(normalize_stds).view(3, 1, 1).to(device)

    denorm_batch = adv_batch * stds_tensor + means_tensor
    denorm_batch = torch.clamp(denorm_batch, 0.0, 1.0)
    
    # Convert to CPU numpy for PIL
    denorm_batch_np = denorm_batch.detach().cpu().numpy()
    mask_np = mask_tensor.detach().cpu().numpy()
    
    # Ensure mask is 2D (H, W) for the alpha channel
    if mask_np.ndim == 4:    # Shape [1, 1, H, W]
        mask_np = mask_np[0, 0]
    elif mask_np.ndim == 3:  # Shape [1, H, W]
        mask_np = mask_np[0]

    # Convert mask to 0-255 alpha values
    patch_alpha = (mask_np * 255).astype(np.uint8)

    for i, filename in enumerate(filenames):
        # Scale RGB to 0-255 and format as (H, W, 3)
        patch_rgb = (denorm_batch_np[i] * 255).astype(np.uint8) 
        patch_rgb = np.transpose(patch_rgb, (1, 2, 0)) 
        
        # Create empty RGBA array and populate
        rgba_image = np.zeros((patch_rgb.shape[0], patch_rgb.shape[1], 4), dtype=np.uint8)
        rgba_image[..., :3] = patch_rgb
        rgba_image[..., 3] = patch_alpha
        
        # Save as PNG
        img = Image.fromarray(rgba_image, 'RGBA')
        save_name = "patch_" + os.path.splitext(os.path.basename(filename))[0] + ".png"
        save_path = os.path.join(target_directory, save_name)
        img.save(save_path)



def compute_adversarial_examples(batch, model, labels, attack_type=None, epsilons = None):


    # vit_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(device).eval()
    # swin_model = swin_b(weights=Swin_B_Weights.IMAGENET1K_V1).to(device).eval()
    # maxvit_model = maxvit_t(weights=MaxVit_T_Weights.IMAGENET1K_V1).to(device).eval()
    # #swin_v2_model = swin_v2_b(weights=Swin_V2_B_Weights.IMAGENET1K_V1).to(device).eval()

    # # 2. Wrap them in the Ensemble (See my previous message for this class)
    # # NOTE: Move your normalize_means/stds logic into THIS wrapper so it only happens once!
    # ensemble_model = EnsembleWrapper([vit_model, swin_model, maxvit_model])

    # # 3. Wrap the Ensemble in EOT
    # # Pass the ensemble_model in. Make sure you REMOVE the normalization step 
    # # from inside your EOT wrapper's forward() function so it doesn't double-dip.
    # eot_model = EOTDiverseInputWrapperParallel(
    #     model=ensemble_model, 
    #     prob=0.5, 
    #     random_EOT=num_random_EOT, 
    #     eot_samples=random_step_avg
    # )
    if ATTACK_SOURCE == 'solo':

    # The model passed into this function is already the
    # current model from the outer benchmark loop.
    #
    # Keep EnsembleWrapper because it handles normalization
    # and works perfectly fine with one model.
        attack_model = EnsembleWrapper([
            model
        ])

    elif ATTACK_SOURCE == 'ensemble':

        vit_model = vit_b_16(
            weights=ViT_B_16_Weights.IMAGENET1K_V1
        ).to(device).eval()

        swin_model = swin_b(
            weights=Swin_B_Weights.IMAGENET1K_V1
        ).to(device).eval()

        maxvit_model = maxvit_t(
            weights=MaxVit_T_Weights.IMAGENET1K_V1
        ).to(device).eval()

        attack_model = EnsembleWrapper([
            vit_model,
            swin_model,
            maxvit_model
        ])

    else:
        raise ValueError(
            f"Unknown ATTACK_SOURCE: {ATTACK_SOURCE}"
        )

    eot_model = EOTDiverseInputWrapperParallel(
        model=attack_model, 
        prob=0.5, 
        random_EOT=num_random_EOT, 
        eot_samples=random_step_avg
    )


    _, _, H,W = batch.shape

    mask, patch_coords = generate_mask(
    (H, W),
    PATCH_SIZE,
    device
    ) 

    # --- NEW: Create a starting batch where the patch area is pure random noise ---
    # This destroys the "Stop Sign" pixels in the patch area so Foolbox can't use them as a base.
    random_noise = torch.rand_like(batch)
    starting_batch = batch * (1 - mask) + random_noise * mask
    starting_batch = starting_batch.detach().clone() # Detach to ensure a clean computational graph

    # 4. Wrap the EOT in the Mask
    # Keep passing the TRUE clean batch here so the background remains pristine
    
    masked_model = MaskWrapper_TV(
        model=eot_model,
        clean_batch=batch,
        mask=mask,
        patch_coords=patch_coords,
        lambda_tv=TV_LAMBDA,
        beta=TV_BETA,
    )

    masked_model.eval()

    # masked_model = MaskWrapper(
    #     model=eot_model, 
    #     clean_batch=batch, 
    #     mask=mask, 
    #     patch_coords= patch_coords,
    #     block_size=5
    # )
    masked_model.eval()

    # 5. Hand the whole monstrosity to Foolbox
    fmodel = fb.PyTorchModel(masked_model, bounds=(0, 1), device=device)

   
    if attack_type == 'LinfPGD': ###test without epsilon doesnt work
        attack = LinfPGD(random_start=False)
        # epsilons= epsilons if epsilons != None else [ 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.02, 0.1, 0.3, 0.6, 0.9]
        epsilons= epsilons if epsilons != None else [0.9, 1]
        # epsilons = None
    elif attack_type == 'L2PGD':
        attack = L2PGD()
        epsilons= epsilons if epsilons != None else [0.5, 1.0, 3.0, 5.0]
    elif attack_type == 'L1PGD':
        attack = L1PGD()
        epsilons= epsilons if epsilons != None else [100.0, 500.0, 1000.0] #500 already had 100% success rate
    elif attack_type == 'FGM':
        attack = FGM()
        epsilons= epsilons if epsilons != None else [0.5, 1.0, 3.0, 5.0] 
    elif attack_type == 'FGSM':
        attack = FGSM()
        # epsilons= epsilons if epsilons != None else [ 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.02,0.1, 0.3, 0.6,  0.9]
        epsilons= epsilons if epsilons != None else [0.9, 1]
    elif attack_type == 'LinfIFGSM':
        attack = LinfBasicIterativeAttack(steps = 40, rel_stepsize= 0.05, random_start=False)
        epsilons= epsilons if epsilons != None else [0.9, 1]
    elif attack_type == 'MIM': #M-DI2-FGSM
        attack = MIFGSM(steps = 40, rel_stepsize= 0.05, momentum= 0.8, random_start=False) #fine tuned to improve performance w/EOT
        # epsilons= epsilons if epsilons != None else [ 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.02,0.1, 0.3, 0.6,  0.9]
        epsilons= epsilons if epsilons != None else [0.9, 1]
    elif attack_type == 'LinfDF':
        attack = LinfDeepFoolAttack()
        # epsilons= epsilons if epsilons != None else [ 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.02,0.1, 0.3, 0.6,  0.9]
        epsilons= epsilons if epsilons != None else [0.9, 1]
    elif attack_type == 'L2DF':
        attack = L2DeepFoolAttack()
        epsilons= epsilons if epsilons != None else [0.5, 1.0, 3.0, 5.0]
    elif attack_type == 'L1FGSM':
        attack = L1FastGradientAttack()
        epsilons= epsilons if epsilons != None else [100.0, 500.0, 1000.0]
    elif attack_type == 'L1MIM':
        attack = L1MomentumIterativeFastGradientMethod()
        epsilons= epsilons if epsilons != None else [100.0, 500.0, 1000.0]
    

    else: 
        print("Unsupported attack type. Choose from 'Linf', 'L2', or 'L1'.")
        return
    
    # --- NEW: Pass the noise-initialized batch to Foolbox instead of the clean image ---
    _, advs, success = attack(fmodel, starting_batch, labels, epsilons=epsilons)    # success_rates = success.float().mean(axis=1) * 100
    # print(attack_type,epsilons, success_rates, success)

    batch_advs_tensor = torch.stack(advs, dim=0).to(device) # this is giving me torch.Size([4, 10, 3, 224, 224]) so the different epsilon values are included. 
    advs_flat_tensor = batch_advs_tensor.reshape(-1, *batch_advs_tensor.shape[2:])
    # print(batch_advs_tensor.shape, advs_flat_tensor.shape)
    normalize = transforms.Normalize(mean=normalize_means, std=normalize_stds)
    batch_advs_normalized = normalize(advs_flat_tensor)
    # save_adversarial_images(batch_advs_normalized,attack_type)
    return batch_advs_normalized, success, epsilons, mask



def prepare_batch(image_array, norm = 1):
    if len(image_array) == 0:
        print("Please provide image paths")
        return None
    
    tensor_list = []

    for path in image_array:
        tensor_list.append(prepare_image(path, norm))


    batch_tensor = torch.stack(tensor_list, dim=0)
    
    return batch_tensor.to(device)

def get_image_paths(directory, extensions=('.jpg', '.jpeg', '.ppm', '.png')):
    image_paths = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(extensions):
                fullpath = os.path.join(root, file)
                image_paths.append(fullpath)

    print(f'Found {len(image_paths)} images in total.')

    if len(image_paths) == 0:
        print("No images found in the specified directory.")
        return []
        
    return image_paths





def main():
    global current_test_model

    experiment_name = get_experiment_name()

    experiment_root = os.path.join(
        ROOT,
        experiment_name
    )

    os.makedirs(experiment_root, exist_ok=True)

    print(f"Experiment: {experiment_name}")

    # 2. CHANGED: Load the static list instead of scanning directory
    json_file_path = set_of_images # Make sure this file exists!
    print(f"Loading images from {json_file_path}...")
    
    with open(json_file_path, 'r') as f:
        clean_images_data = json.load(f)

    # Optional: If you want exactly 200 and the file has more, sample here.
    # If the file was already sampled to 200, this does nothing.
    if len(clean_images_data) > SAMPLE_SIZE:
        print(f"Subsampling {SAMPLE_SIZE} from {len(clean_images_data)} loaded images.")
        clean_images_data = random.sample(clean_images_data, SAMPLE_SIZE)
    
    # 3. CHANGED: Outer loop iterates models
    for model_name in model_types.keys():

        print(f"STARTING BENCHMARK FOR: {model_name}")
        current_test_model = model_name
        
        weights = model_types[current_test_model][1].IMAGENET1K_V1
        model = model_types[current_test_model][0](weights=weights).to(device)
        model.eval()
        categories = weights.meta["categories"]

        attack_suite = ['LinfPGD','LinfIFGSM','MIM', 'LinfDF']

        results_db = {
            "model": current_test_model,
            "images": [], 
            "original_labels": [],
            "attacks": {} 
        }

        for attack in attack_suite:
            results_db["attacks"][attack] = []
        
        # 4. CHANGED: Main Processing Loop
        # We iterate directly over the loaded JSON list in batches
        total_batches = (len(clean_images_data) + BATCH_SIZE - 1) // BATCH_SIZE
        
        for k in tqdm(range(0, len(clean_images_data), BATCH_SIZE), total=total_batches, desc=f"Attacking {model_name}"):
            
            # Slice the list
            batch_items = clean_images_data[k : k + BATCH_SIZE]
            
            # Prepare Inputs
            # Note: prepare_batch_from_json uses your existing prepare_image logic
            clean_batch_unnormalized = prepare_batch_from_json(batch_items, norm=0)
            
            # Get labels directly from JSON (assuming they are correct as per previous step)
            # JSON keys might vary based on how you saved them. 
            # If saved as 'label_index', use that.
            batch_label_indices = [item['label_index'] for item in batch_items]
            clean_labels_batch = torch.tensor(batch_label_indices).to(device)
            
            current_batch_filenames = [item['filename'] for item in batch_items]
            current_batch_size = len(batch_items)
            
            # Update DB with image info (only need to do this once, but doing it per batch is fine)
            # We add them to results_db so the final JSON has the list of images used
            results_db["images"].extend(current_batch_filenames)
            results_db["original_labels"].extend([item['label_name'] for item in batch_items])

            # Run Attacks
            for attack in tqdm(attack_suite, desc="Current Batch Attacks", leave=False):
                
                # Compute Adversaries (ADDED 'mask' to unpacked variables)
                batch_advs_normalized, success_tensor, eps_used, mask = compute_adversarial_examples(
                    clean_batch_unnormalized, model, clean_labels_batch, attack
                )

                # Process Epsilon results
                for i, eps in enumerate(eps_used):
                    start_slice = i * current_batch_size
                    end_slice = (i + 1) * current_batch_size
                    current_adv_imgs = batch_advs_normalized[start_slice : end_slice]

                    # 1. Save Full Adversarial Images
                    save_dir = os.path.join(
                        experiment_root,
                        current_test_model,
                        attack,
                        f'eps_{eps}'
                    )
                    save_adversarial_images(current_adv_imgs, current_batch_filenames, save_dir)
                    
                    # 2. NEW: Save Transparent Patches in a subfolder
                    patch_dir = os.path.join(save_dir, 'patches')
                    save_isolated_patches(current_adv_imgs, mask, current_batch_filenames, patch_dir)
                    
                    # Evaluate Success (Re-inference)
                    # ... [rest of evaluation logic remains exactly the same]
                    
                    # Evaluate Success (Re-inference)
                    top2_probs, top2_indices = get_topk_predictions(current_adv_imgs, model, k=2)
                    top1_preds = top2_indices[:, 0]
                    
                    # Success = Predicted Label != Original Label (Untargeted)
                    did_it_fool_tensor = (top1_preds != clean_labels_batch)
                    did_it_fool = did_it_fool_tensor.cpu().tolist()

                    probs_list = top2_probs.cpu().tolist()
                    indices_list = top2_indices.cpu().tolist()
                    labels_list = [[categories[idx] for idx in pair] for pair in indices_list]

                    # Store in DB
                    existing_entry = next((item for item in results_db["attacks"][attack] if item["epsilon"] == eps), None)
                    
                    if existing_entry:
                        existing_entry["success_per_image"].extend(did_it_fool)
                        existing_entry["top2_probs"].extend(probs_list)
                        existing_entry["top2_labels"].extend(labels_list)
                    else:
                        results_db["attacks"][attack].append({
                            "epsilon": eps,
                            "success_per_image": did_it_fool,
                            # We calculate the rate later or incrementally update it
                            "success_rate": 0, 
                            "top2_probs": probs_list,
                            "top2_labels": labels_list
                        })

                # Cleanup Attack Tensors
                del batch_advs_normalized, success_tensor
                torch.cuda.empty_cache()

            # Cleanup Batch
            del clean_batch_unnormalized, clean_labels_batch
            gc.collect()

        # 5. CHANGED: Finalize Stats
        # Calculate final success rates after all batches are done
        for attack in attack_suite:
            for entry in results_db["attacks"][attack]:
                full_list = entry["success_per_image"]
                if full_list:
                    entry["success_rate"] = sum(full_list) / len(full_list) * 100

        output_file = os.path.join(
            experiment_root,
            f'{model_name}.json'
        )
        with open(output_file, 'w') as f:
            json.dump(results_db, f, indent=4)
            
        print(f"Stats for {model_name} saved to {output_file}")
        
        # Cleanup Model
        del model
        del weights
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    #print(timm.list_models())
    main()
