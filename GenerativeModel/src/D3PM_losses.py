"""
D3PM Loss Functions for ARCADIAMP Generative Model

This module implements loss functions used in training D3PM (Discrete Denoising 
Diffusion Probabilistic Models) for peptide sequence generation.

Key Loss Functions:
- D3PMCELoss: Standard cross-entropy loss with padding handling
- D3PMCEWeightedLoss: Weighted cross-entropy loss for sequence-specific importance
- D3PMLVBLoss: Lower Variational Bound loss for sequence diffusion
- OAMaskedCrossEntropyLoss: Masked cross-entropy for order-agnostic diffusion

References:
- Austin et al. "Structured Denoising Diffusion Models in Discrete State-Spaces" (2021)
- Hoogeboom et al. "Autoregressive Diffusion Models" (2021)

Author: ARCADIAMP Team
"""

import torch
from torch.nn import CrossEntropyLoss, KLDivLoss
from evodiff.utils import Tokenizer
from sequence_models.constants import MSA_AAS


def sample_prior(a, b, _len=len(MSA_AAS)):
    """
    Create uniform prior distribution for KL divergence at T → ∞.
    
    The prior represents a stationary distribution over amino acid tokens,
    assuming uniform probability for all possible amino acids.
    
    Args:
        a (int): First dimension size
        b (int): Second dimension size  
        _len (int): Vocabulary size (number of amino acids)
        
    Returns:
        torch.Tensor: Uniform prior distribution tensor of shape (a, b)
    """
    prior = torch.empty(a, b)
    prior = torch.ones_like(prior) / _len
    return prior


def sample_priorMSA(a, b, c, _len=MSA_AAS):
    """
    Create uniform prior distribution for MSA (Multiple Sequence Alignment) data.
    
    Similar to sample_prior but for 3D MSA tensors.
    
    Args:
        a (int): Batch dimension
        b (int): Sequence dimension  
        c (int): Position dimension
        _len: MSA amino acid vocabulary
        
    Returns:
        torch.Tensor: Uniform prior distribution tensor of shape (a, b, c)
    """
    prior = torch.empty(a, b, c)
    prior = torch.ones_like(prior) / len(_len)
    return prior


class OAMaskedCrossEntropyLoss(CrossEntropyLoss):
    """
    Masked cross-entropy loss for order-agnostic (OA) diffusion models.
    
    This loss function evaluates cross-entropy at specific masked locations in sequences,
    with optional reweighting according to Hoogeboom et al.'s OARDM approach.
    
    The reweighting term is: 1/(D-t+1) where D is sequence length and t is timestep.
    
    Args:
        weight: Class weights for cross-entropy loss
        reduction: Reduction method ('none', 'mean', 'sum')
        reweight (bool): Whether to apply OARDM reweighting
        tokenizer: Tokenizer for sequence processing
        
    Input shapes:
        - pred: (N, L, n_tokens) - Model predictions
        - tgt: (N, L) - Target sequences
        - mask: (N, L) - Boolean mask for evaluation positions
        - timesteps: (N, L) - Timestep information for reweighting  
        - input_mask: (N, L) - Boolean mask for non-padded positions
        
    Returns:
        tuple: (ce_losses, nll_losses) - Reweighted and standard losses
    """
    
    def __init__(self, weight=None, reduction='none', reweight=True, tokenizer=Tokenizer()):
        self.reweight = reweight
        self.tokenizer = tokenizer
        super().__init__(weight=weight, reduction=reduction)
        
    def forward(self, pred, tgt, mask, timesteps, input_mask):
        # Ensure masks have correct dimensions
        if len(mask.shape) == len(pred.shape) - 1:
            mask = mask.unsqueeze(-1)
            input_mask = input_mask.unsqueeze(-1)
            
        # Convert to boolean masks
        mask = mask.bool()
        input_mask = input_mask.bool()
        
        # Count tokens for normalization
        mask_tokens = mask.sum()
        nonpad_tokens = input_mask.sum(dim=1)
        
        # Select predictions and targets at masked positions
        p = torch.masked_select(pred, mask).view(mask_tokens, -1)
        t = torch.masked_select(tgt, mask.squeeze())
        
        # Compute base loss
        loss = super().forward(p, t)
        nll_losses = loss.sum()
        
        if self.reweight:
            # Apply Hoogeboom OARDM reweighting
            rwt_term = 1.0 / timesteps
            rwt_term = rwt_term.repeat_interleave(timesteps)
            _n_tokens = nonpad_tokens.repeat_interleave(timesteps)
            ce_loss = _n_tokens * rwt_term * loss
            ce_losses = ce_loss.sum()
        else:
            ce_losses = nll_losses
            
        return ce_losses, nll_losses.to(torch.float64)


class D3PMCELoss(CrossEntropyLoss):
    """
    Standard cross-entropy loss for D3PM with padding handling.
    
    This loss function wraps PyTorch's CrossEntropyLoss to properly handle
    padded sequences by masking out padding positions during loss computation.
    
    Args:
        weight: Class weights for cross-entropy computation
        reduction: Loss reduction method ('mean', 'sum', 'none')
        tokenizer: Tokenizer instance for vocabulary size
        sequences (bool): If True, use sequence mode; if False, use MSA mode
        
    Input shapes:
        - pred: (N, L, K) for sequences or (N, D, L, K) for MSAs
        - tgt: (N, L) for sequences or (N, D, L) for MSAs  
        - input_mask: (N, L) or (N, D, L) boolean mask of non-padded positions
        
    Returns:
        torch.Tensor: Mean cross-entropy loss over non-padded positions
    """
    
    def __init__(self, weight=None, reduction='mean', tokenizer=Tokenizer(), sequences=True):
        self.tokenizer = tokenizer
        self.sequences = sequences
        super().__init__(weight=weight, reduction=reduction)
        
    def forward(self, pred, tgt, input_mask):
        # Select appropriate vocabulary size
        if self.sequences:
            p = pred[:, :, :self.tokenizer.K]
        else:  # MSA mode
            p = pred[:, :, :, :self.tokenizer.K]
            
        # Mask out padded positions
        nonpad_loc = input_mask.bool()
        p_unpadded = torch.masked_select(p, nonpad_loc.unsqueeze(-1).expand(p.shape))
        p_unpadded = p_unpadded.reshape(-1, self.tokenizer.K)
        t_unpadded = torch.masked_select(tgt, nonpad_loc)
        
        # Compute cross-entropy loss
        ce_loss = super().forward(p_unpadded, t_unpadded)
        return ce_loss


class D3PMCEWeightedLoss(CrossEntropyLoss):
    """
    Weighted cross-entropy loss for D3PM with sequence-specific importance weighting.
    
    This loss function extends D3PMCELoss to support per-sequence weighting,
    allowing the model to focus training on sequences with higher importance
    (e.g., based on activity, toxicity, or other biological properties).
    
    Args:
        weight: Class weights for cross-entropy computation
        reduction: Must be 'none' to enable sequence-specific weighting
        tokenizer: Tokenizer instance for vocabulary size
        sequences (bool): If True, use sequence mode; if False, use MSA mode
        
    Input shapes:
        - pred: (N, L, K) - Model predictions
        - tgt: (N, L) - Target sequences
        - input_mask: (N, L) - Boolean mask of non-padded positions
        - seq_weights: (N,) - Per-sequence importance weights
        
    Returns:
        torch.Tensor: Weighted mean cross-entropy loss across sequences
    """
    
    def __init__(self, weight=None, reduction='none', tokenizer=Tokenizer(), sequences=True):
        self.tokenizer = tokenizer
        self.sequences = sequences
        super().__init__(weight=weight, reduction=reduction)
        
    def forward(self, pred, tgt, input_mask, seq_weights):
        # Select appropriate vocabulary size
        if self.sequences:
            p = pred[:, :, :self.tokenizer.K]
        else:  # MSA mode
            p = pred[:, :, :, :self.tokenizer.K]
            
        # Mask out padded positions
        nonpad_loc = input_mask.bool()
        p_unpadded = torch.masked_select(p, nonpad_loc.unsqueeze(-1).expand(p.shape))
        p_unpadded = p_unpadded.reshape(-1, self.tokenizer.K)
        t_unpadded = torch.masked_select(tgt, nonpad_loc)
        
        # Compute loss for each position
        ce_loss = super().forward(p_unpadded, t_unpadded)
        
        # Sum losses per sequence
        summed_losses = torch.zeros(pred.size(0), device=p_unpadded.device)
        start_index = 0
        input_mask_sum = input_mask.sum(1).tolist()
        input_mask_int_list = [int(num) for num in input_mask_sum]
        
        for i, num_elements in enumerate(input_mask_int_list):
            end_index = start_index + num_elements
            summed_losses[i] = ce_loss[start_index:end_index].sum()
            start_index = end_index
            
        # Apply sequence-specific weights and return mean
        weighted_loss = summed_losses * seq_weights
        return weighted_loss.mean()

class D3PMLVBLoss(KLDivLoss):
    """
    Lower Variational Bound (LVB) loss for D3PM sequence diffusion.
    
    This loss implements the variational lower bound from Austin et al.'s D3PM paper,
    combining reconstruction loss at t=1 and KL divergence terms for intermediate timesteps.
    
    The loss consists of three components:
    1. L_0: Reconstruction loss (cross-entropy) at t=1
    2. L_T: KL divergence to prior at t=T_max (approaches zero)  
    3. L_t: KL divergence between true and predicted reverse process
    
    Args:
        tmax (int): Maximum number of diffusion timesteps
        reduction (str): KL divergence reduction method
        log_target (bool): Whether KL target is in log space
        tokenizer: Tokenizer instance for vocabulary management
        
    Input shapes:
        - src_onehot: (B, L, K) - Original sequence one-hot encoded
        - q: (B, L, K) - Forward process probability distribution
        - predictions: (B, L, K) - Model predictions
        - tgt: (B, L) - Corrupted sequence (tokenized)
        - tgt_onehot: (B, L, K) - Corrupted sequence one-hot encoded
        - input_mask: (B, L) - Boolean mask for non-padded positions
        - timestep: (B,) - Timestep for each sample in batch
        - Q: (K, K) - Single-step transition matrix
        - Q_bar: (T, K, K) - Cumulative transition matrices
        
    Returns:
        torch.Tensor: Lower variational bound loss averaged over batch
    """
    
    def __init__(self, tmax=500, reduction='batchmean', log_target=False, tokenizer=Tokenizer()):
        self.tmax = tmax
        self.tokenizer = tokenizer
        self.K = self.tokenizer.K
        super().__init__(reduction=reduction, log_target=log_target)
        self.reconstruction_loss = D3PMCELoss(tokenizer=self.tokenizer)

    def forward(self, src_onehot, q, predictions, tgt, tgt_onehot, input_mask, timestep, Q, Q_bar):
        # Apply softmax to model predictions (ignore special tokens)
        p = torch.nn.functional.softmax(predictions[:, :, :self.K], dim=2)
        losses = []
        nonpad_loc = input_mask.sum(axis=1)
        
        for i in range(tgt.shape[0]):  # Process each sample in batch
            D = int(nonpad_loc[i].item())  # Get sequence length (non-padded)
            
            if timestep[i] == 1:
                # Reconstruction loss L_0 at t=1
                r_loss = self.reconstruction_loss(
                    predictions[i].unsqueeze(0), 
                    tgt[i].unsqueeze(0), 
                    input_mask[i].unsqueeze(0)
                )
                losses.append(r_loss)
                
            elif timestep[i] == self.tmax:
                # KL divergence to prior L_T at t=T_max
                q_true = q[i, :D]
                prior = sample_prior(q_true.shape[0], q_true.shape[1], _len=self.K)
                prior = prior.to(tgt.device)
                kl_loss_i = super().forward(prior.log(), q_true)
                losses.append(kl_loss_i)
                
            else:
                # KL divergence L_t for intermediate timesteps
                # Compare q(x_{t-1}|x_t, x_0) with p_θ(x_{t-1}|x_t)
                
                pred = p[i, :D]
                pred = pred.to(torch.float64)
                x_t = src_onehot[i, :D]
                x_0 = tgt_onehot[i, :D]

                # Calculate marginal p_θ distribution
                A = torch.mm(x_t, torch.t(Q[timestep[i]]))  # [L, K]
                B = torch.mm(x_0, Q_bar[timestep[i] - 1])  # [L, K]
                Q_expand = Q_bar[timestep[i] - 1].unsqueeze(0).expand(A.shape[0], self.K, self.K)
                B_pred = torch.mul(pred.unsqueeze(2), Q_expand)

                q_t = torch.mul(A.unsqueeze(1), B_pred)
                p_theta_marg = torch.bmm(torch.transpose(q_t, 1, 2), pred.unsqueeze(2)).squeeze()

                # Calculate true reverse process q_{t-1}
                num = torch.mul(A, B)
                denom = torch.bmm(
                    torch.mm(x_0, Q_bar[timestep[i]]).unsqueeze(1), 
                    x_t.unsqueeze(2)
                )
                q_t_minus1 = num / denom.squeeze().unsqueeze(1)

                # Normalize and compute KL divergence
                p_theta_marg = p_theta_marg / p_theta_marg.sum(axis=1, keepdim=True)
                p_theta_marg = p_theta_marg.to(tgt.device)
                kl_loss_i = super().forward(p_theta_marg.log(), q_t_minus1)
                losses.append(kl_loss_i)

        # Average loss across batch
        losses = torch.stack(losses)
        lvb = losses.sum() / tgt.shape[0]
        return lvb


class D3PMLVBLossMSA(KLDivLoss):
    """
    Lower Variational Bound (LVB) loss for D3PM on Multiple Sequence Alignments.
    
    Extension of D3PMLVBLoss for MSA data with additional sequence and position dimensions.
    Handles the complexity of diffusion over aligned sequences while maintaining
    the same theoretical framework.
    
    Args:
        tmax (int): Maximum number of diffusion timesteps
        reduction (str): KL divergence reduction method
        log_target (bool): Whether KL target is in log space
        tokenizer: Tokenizer instance for vocabulary management
        
    Input shapes:
        - src_onehot: (B, D, L, K) - Original MSA one-hot encoded
        - q: (B, D, L, K) - Forward process probability distribution
        - predictions: (B, D, L, K) - Model predictions
        - tgt: (B, D, L) - Corrupted MSA (tokenized)
        - tgt_onehot: (B, D, L, K) - Corrupted MSA one-hot encoded
        - input_mask: (B, D, L) - Boolean mask for non-padded positions
        - timestep: (B,) - Timestep for each sample in batch
        - Q: (K, K) - Single-step transition matrix
        - Q_bar: (T, K, K) - Cumulative transition matrices
        
    Returns:
        torch.Tensor: Lower variational bound loss averaged over batch
    """
    
    def __init__(self, tmax=500, reduction='batchmean', log_target=False, tokenizer=Tokenizer()):
        self.tmax = tmax
        self.tokenizer = tokenizer
        self.K = tokenizer.K
        super().__init__(reduction=reduction, log_target=log_target)
        self.reconstruction_loss = D3PMCELoss(tokenizer=self.tokenizer, sequences=False)

    def forward(self, src_one_hot, q, predictions, tgt, tgt_one_hot, input_mask, timestep, Q, Q_bar):
        # Apply softmax to predictions (ignore special tokens)
        p = torch.nn.functional.softmax(predictions[:, :, :, :self.K], dim=3)
        losses = []
        nonpad_loc = input_mask.sum(axis=2)
        
        for i in range(len(tgt)):  # Process each MSA in batch
            # All sequences in MSA are padded to same length - use first as reference
            D = int(nonpad_loc[i][0])
            
            if timestep[i] == 1:
                # Reconstruction loss L_0
                r_loss = self.reconstruction_loss(
                    predictions[i].unsqueeze(0), 
                    tgt[i].unsqueeze(0), 
                    input_mask[i].unsqueeze(0)
                )
                losses.append(r_loss)
                
            elif timestep[i] == self.tmax:
                # KL divergence to prior L_T  
                q_true = q[i, :, :D, :]
                prior = sample_priorMSA(
                    q_true.shape[0], q_true.shape[1], q_true.shape[2], 
                    _len=self.tokenizer.alphabet
                )
                prior = prior.to(tgt.device)
                kl_loss_i = super().forward(prior.log(), q_true)
                losses.append(kl_loss_i)
                
            else:
                # KL divergence L_t for intermediate timesteps
                # Flatten MSA dimensions for processing
                pred = p[i, :, :D, :self.K].flatten(start_dim=0, end_dim=1)
                pred = pred.to(torch.float64)
                x_t = src_one_hot[i, :, :D, :self.K].flatten(start_dim=0, end_dim=1)
                x_0 = tgt_one_hot[i, :, :D, :self.K].flatten(start_dim=0, end_dim=1)

                # Calculate marginal p_θ distribution
                A = torch.mm(x_t, torch.t(Q[timestep[i]]))
                B = torch.mm(x_0, Q_bar[timestep[i] - 1])
                Q_expand = Q_bar[timestep[i] - 1].unsqueeze(0).expand(A.shape[0], self.K, self.K)
                B_pred = torch.mul(pred.unsqueeze(2), Q_expand)
                q_t = torch.mul(A.unsqueeze(1), B_pred)
                p_theta_marg = torch.bmm(torch.transpose(q_t, 1, 2), pred.unsqueeze(2)).squeeze()
                p_theta_marg = p_theta_marg / p_theta_marg.sum(axis=1, keepdim=True)
                p_theta_marg = p_theta_marg.to(tgt.device)

                # Calculate true reverse process
                num = torch.mul(A, B)
                denom = torch.bmm(
                    torch.mm(x_0, Q_bar[timestep[i] - 1]).unsqueeze(1), 
                    x_t.unsqueeze(2)
                )
                q_t_minus1 = num / denom.squeeze().unsqueeze(1)

                kl_loss_i = super().forward(p_theta_marg.log(), q_t_minus1)
                losses.append(kl_loss_i)

        # Average loss across batch
        losses = torch.stack(losses)
        lvb = losses.sum() / tgt.shape[0]
        return lvb