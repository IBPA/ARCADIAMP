"""
D3PM Data Collation Module for ARCADIAMP

This module provides data collation utilities for training D3PM models on protein sequences
and Multiple Sequence Alignments (MSAs). It handles batching, padding, and the forward
diffusion process for discrete diffusion models.

Key Components:
- Padding utilities for sequences and MSAs
- Forward diffusion sampling functions
- D3PMCollater class for batch processing
- Support for both sequence and MSA modes

The collater handles the forward diffusion process by:
1. Sampling timesteps for each sequence
2. Applying noise according to transition matrices
3. Preparing batched data for model training

Author: ARCADIAMP Team
"""

import numpy as np
import torch
from evodiff.utils import Tokenizer
from sequence_models.constants import PAD, PROTEIN_ALPHABET, GAP


def _pad(tokenized, value, dim=2):
    """
    Pad a batch of tokenized sequences to uniform length.
    
    This utility function pads sequences in a batch to the same length,
    supporting both 2D (tokenized) and 3D (one-hot) tensor formats.
    
    Args:
        tokenized (list): List of sequences to pad
        value (int/float): Padding value to use
        dim (int): Dimension mode - 2 for tokenized, 3 for one-hot
        
    Returns:
        torch.Tensor: Padded batch tensor
        
    Raises:
        NotImplementedError: If dim > 3 is requested
    """
    batch_size = len(tokenized)
    max_len = max(len(t) for t in tokenized)
    
    if dim == 3:  # One-hot encoded sequences
        categories = tokenized[0].shape[-1]
        output = torch.zeros((batch_size, max_len, categories)) + value
        for row, t in enumerate(tokenized):
            output[row, :len(t), :] = t
    elif dim == 2:  # Tokenized sequences
        output = torch.zeros((batch_size, max_len)) + value
        for row, t in enumerate(tokenized):
            output[row, :len(t)] = t
    else:
        raise NotImplementedError(f"Padding not supported for dim={dim}, max supported is 3")
        
    return output


def _pad_msa(tokenized, num_seq, max_len, value, dim=3):
    """
    Pad a batch of MSA (Multiple Sequence Alignment) data to uniform dimensions.
    
    MSAs have an additional sequence dimension compared to single sequences,
    requiring specialized padding to handle the (batch, num_sequences, length) structure.
    
    Args:
        tokenized (list): List of MSA tensors to pad
        num_seq (int): Number of sequences in each MSA
        max_len (int): Maximum sequence length to pad to
        value (int/float): Padding value
        dim (int): Dimension mode - 3 for tokenized MSA, 4 for one-hot MSA
        
    Returns:
        torch.Tensor: Padded MSA batch tensor
        
    Raises:
        NotImplementedError: If dim > 4 is requested
    """
    batch_size = len(tokenized)
    
    if dim == 4:  # One-hot encoded MSA
        categories = tokenized[0].shape[-1]
        output = torch.zeros((batch_size, num_seq, max_len, categories), dtype=torch.long) + value
        for i in range(batch_size):
            output[i, :, :len(tokenized[i][0]), :] = tokenized[i]
    elif dim == 3:  # Tokenized MSA
        output = torch.zeros((batch_size, num_seq, max_len), dtype=torch.long) + value
        for i in range(batch_size):
            output[i, :, :len(tokenized[i][0])] = tokenized[i]
    else:
        raise NotImplementedError(f"MSA padding not supported for dim={dim}, max supported is 4")
        
    return output


def sample_transition_matrix(x_0, Q_bar):
    """
    Sample from the forward diffusion process using precomputed transition matrices.
    
    This function applies the forward diffusion process by sampling from:
    q(x_t | x_0) = x_0 * Q_bar_t
    
    where Q_bar_t is the cumulative product of transition matrices up to timestep t.
    
    Args:
        x_0 (torch.Tensor): Original sequences (one-hot encoded)
        Q_bar (torch.Tensor): Cumulative transition matrices [T, K, K]
        
    Returns:
        tuple: (sampled_sequences, probabilities) - Noisy sequences and their probabilities
    """
    p_next_step = torch.mm(x_0, Q_bar)
    next_step = torch.multinomial(p_next_step, num_samples=1)
    return next_step.squeeze(), p_next_step


class OAMaskCollater(object):
    """
    Order-Agnostic Masked Collater for OA-ARDM (Order Agnostic Autoregressive Diffusion Models).
    
    This collater implements the masking strategy from Hoogeboom et al.'s Order-Agnostic 
    Autoregressive Diffusion Models, where positions are randomly masked according to
    a schedule that depends on sequence length and timestep.
    
    The masking follows: num_masked = D - t + 1, where D is sequence length and t is timestep.
    
    Args:
        tokenizer: Tokenizer instance for sequence processing
        
    Returns:
        tuple: (src, timesteps, targets, masks)
            - src: Masked sequences for model input
            - timesteps: Number of masked positions per sequence
            - targets: Original tokenized sequences  
            - masks: Boolean masks indicating masked positions
    """
    
    def __init__(self, tokenizer=Tokenizer()):
        self.tokenizer = tokenizer

    def __call__(self, sequences):
        tokenized = [torch.tensor(self.tokenizer.tokenize(s)) for s in sequences]
        max_len = max(len(t) for t in tokenized)
        src = []
        timesteps = []
        masks = []
        mask_id = torch.tensor(self.tokenizer.mask_id, dtype=torch.int64)
        
        for i, x in enumerate(tokenized):
            # Sample timestep and determine masking
            D = len(x)  # Sequence length
            if D <= 1:
                t = 1
            else:
                t = np.random.randint(1, D)
            num_mask = (D - t + 1)  # OA-ARDM masking schedule
            
            timesteps.append(num_mask)
            
            # Generate random mask positions
            mask_arr = np.random.choice(D, num_mask, replace=False)
            index_arr = np.arange(0, max_len)
            mask = np.isin(index_arr, mask_arr, invert=False).reshape(index_arr.shape)
            
            # Apply masking
            mask = torch.tensor(mask, dtype=torch.bool)
            masks.append(mask)
            x_t = ~mask[0:D] * x + mask[0:D] * mask_id
            src.append(x_t)
        
        # Pad to uniform length
        src = _pad(src, self.tokenizer.pad_id)
        masks = _pad(masks * 1, 0)
        tokenized = _pad(tokenized, self.tokenizer.pad_id)
        
        return (src.to(torch.long), torch.tensor(timesteps), 
                tokenized.to(torch.long), masks)

class D3PMCollater(object):
    """
    D3PM Collater for sequence diffusion training with Markov process transitions.
    
    This collater implements the D3PM diffusion process from Austin et al., handling
    the forward noising process for training discrete diffusion models on protein sequences.
    
    Key features:
    - Supports both BLOSUM-based and random transition matrices
    - Handles sequence-specific importance weighting
    - Manages padding and batching for variable-length sequences
    - Implements proper forward diffusion sampling
    
    Args:
        tokenizer: Tokenizer instance for sequence processing
        num_timesteps (int): Number of diffusion timesteps (default: 100)
        Q (torch.Tensor): Single-step transition matrices [T, K, K]
        Q_bar (torch.Tensor): Cumulative transition matrices [T, K, K]
        
    Returns:
        tuple: Training batch with diffused sequences and metadata
            - src: Noisy sequences (model input)
            - src_one_hot: One-hot encoded noisy sequences
            - timesteps: Sampled timesteps for each sequence
            - targets: Original tokenized sequences
            - targets_one_hot: One-hot encoded original sequences  
            - Q: Transition matrices
            - Q_bar: Cumulative transition matrices
            - q_x: Forward probabilities
            - weights: Sequence importance weights
    """
    
    def __init__(self, tokenizer=Tokenizer(), num_timesteps=100, Q=None, Q_bar=None):
        self.tokenizer = tokenizer
        self.num_timesteps = num_timesteps
        self.K = self.tokenizer.K
        self.Q = Q
        self.Q_bar = Q_bar

    def __call__(self, sequences):
        # Initialize padding for one-hot encoding
        pad_one_hot = torch.zeros((self.K))
        
        # Tokenize sequences and extract weights
        tokenized = [torch.tensor(self.tokenizer.tokenize(s), dtype=torch.int64) for s in sequences]
        weights = [torch.tensor(s[1], dtype=torch.double) for s in sequences]
        
        max_len = max(len(t) for t in tokenized)
        one_hot = pad_one_hot.repeat((len(tokenized), max_len, 1))
        
        # Handle empty sequences (cleanup)
        del_index = None
        for i, t in enumerate(tokenized):
            if len(t) == 0:
                del_index = i
            else:
                one_hot[i, :len(t), :] = self.tokenizer.one_hot(t)
                
        if del_index is not None:
            tokenized.pop(del_index)
            one_hot = torch.cat((one_hot[:del_index], one_hot[del_index + 1:]))
            
        one_hot = one_hot.to(torch.double)
        
        # Initialize output tensors
        src = []
        timesteps = []
        q_x = pad_one_hot.repeat((len(tokenized), max_len, 1))
        src_one_hot = pad_one_hot.repeat((len(tokenized), max_len, 1))
        
        # Apply forward diffusion to each sequence
        for i, t in enumerate(tokenized):
            D = len(t)  # Sequence length
            x = one_hot[i, :D, :]  # Original sequence one-hot
            
            # Sample random timestep for this sequence
            timestep = np.random.randint(1, self.num_timesteps)
            timesteps.append(timestep)
            
            # Apply forward diffusion: q(x_t | x_0)
            x_t, q_x_t = sample_transition_matrix(x, self.Q_bar[timestep])
            src.append(x_t)
            src_one_hot[i, :D, :] = self.tokenizer.one_hot(x_t)
            q_x[i, :D, :] = q_x_t
        
        # Pad to uniform length
        src = _pad(src, self.tokenizer.pad_id)
        tokenized = _pad(tokenized, self.tokenizer.pad_id)
        
        return (
            src.to(torch.long),
            src_one_hot.to(torch.double),
            torch.tensor(timesteps),
            tokenized.to(torch.long),
            one_hot.to(torch.double),
            self.Q,
            self.Q_bar,
            q_x.to(torch.double),
            torch.tensor(weights)
        )


class D3PMCollaterMSA(object):
    """
    D3PM Collater for MSAs to generate batch data according to markov process according to Austin et al.
    inputs:
        msas : array of MSAs
        tokenizer: Tokenizer()
        masking scheme: 'BLOSUM' uses blosum matrix, 'RANDOM' uses uniform transition matrix
        num_timesteps: number of diffusion timesteps

    outputs:
        src : source mutated sequences (model input)
        timesteps: (D-t+1) term
        tokenized: tokenized sequences (target seq)
        masks: masks used to generate src
        Q : markov matrix
        Q_bar: cumulative prod of markov matrix
        q_x : forward transition probabilities
    """
    def __init__(self, tokenizer=Tokenizer(), num_timesteps=100, Q=None, Q_bar=None, num_seqs=64):
        self.tokenizer = tokenizer
        self.num_timesteps = num_timesteps  # Only needed for markov trans, doesnt depend on seq len
        self.K = self.tokenizer.K
        self.Q = Q
        self.Q_bar = Q_bar
        self.num_seqs = num_seqs

    def __call__(self, msas):
        batch_size = len(msas)
        tokenized = list(msas)  # tgt

        # Init arrays to save too
        max_seq_len = max(len(t[0]) for t in tokenized)  # all seqs in MSA are the same len
        timesteps = []
        src = tokenized.copy()
        src_one_hot = tokenized.copy()
        tgt_one_hot = tokenized.copy()
        pad_one_hot = torch.zeros((self.K)) # prepad one hot tensor for saving
        q_x = pad_one_hot.repeat((batch_size, self.num_seqs, max_seq_len, 1))

        for i in range(batch_size):  # enumerate over batch
            tokenized[i] = [torch.tensor(self.tokenizer.tokenizeMSA(s)) for s in msas[i]]
            tgt_one_hot[i] = [self.tokenizer.one_hot(t) for t in tokenized[i]]
            curr_msa = torch.stack(tgt_one_hot[i])
            length, depth, tokens = curr_msa.shape  # length = number of seqs in MSA, depth = # AA in MSA
            curr_msa = curr_msa.flatten(start_dim=0, end_dim=1)
            # Append timestep
            t = np.random.randint(1, self.num_timesteps)  # randomly sample timestep
            timesteps.append(t)
            # Calculate target
            x_t, q_x_t = sample_transition_matrix(curr_msa, self.Q_bar[t])  # x = tgt, x_t = src, Q_bar accounts for time
            # Reshape back to MSA
            x_t = x_t.reshape(length, depth)
            #print(q_x_t.shape)
            q_x_t = q_x_t.reshape(length, depth, tokens)
            src[i] = x_t
            src_one_hot[i] = [self.tokenizer.one_hot(t) for t in x_t]
            q_x[i, :, :depth, :] = q_x_t
            tokenized[i] = torch.stack(tokenized[i])  #replace list with stack
            src_one_hot[i] = torch.stack(src_one_hot[i])
            tgt_one_hot[i] = torch.stack(tgt_one_hot[i])
        # PAD out
        src = _pad_msa(src, self.num_seqs, max_seq_len, self.tokenizer.pad_id)
        tokenized = _pad_msa(tokenized, self.num_seqs, max_seq_len, self.tokenizer.pad_id)
        src_one_hot = _pad_msa(src_one_hot, self.num_seqs, max_seq_len, self.tokenizer.pad_id, dim=4)
        tgt_one_hot = _pad_msa(tgt_one_hot, self.num_seqs, max_seq_len, self.tokenizer.pad_id, dim=4)
        return (src.to(torch.long), src_one_hot.to(torch.double), torch.tensor(timesteps), tokenized.to(torch.long),
                tgt_one_hot.to(torch.double), self.Q, self.Q_bar, q_x.to(torch.double))


class ESMOAMaskCollater(object):
    "Wrapped for OA Collater to operate on ESM w/ ESM alphabet and batch converter/tokens"
    def __init__(self, alphabet):
        self.alphabet= alphabet
        self.batch_converter = alphabet.get_batch_converter()
    def __call__(self, sequences):
        input_data = [("protein0", sequences[0][0])]
        batch_labels, batch_strs, sample = self.batch_converter(input_data)
        #print(batch_labels, batch_strs, sample)
        #print("CLS, EOS INDEX", self.alphabet.cls_idx, self.alphabet.eos_idx)
        max_len = max(len(t) for t in sample)
        src=[]
        timesteps = []
        masks=[]
        mask_id = torch.tensor(self.alphabet.mask_idx, dtype=torch.int64)
        for i,x in enumerate(sample):
            # Randomly generate timestep and indices to mask
            D = len(x) # D should have the same dimensions as each sequence length, minus start stop token
            t = np.random.randint(1, D-1) # randomly sample timestep (don't want to sample start/stop token)
            num_mask = (D-t+1) # from OA-ARMS
            # Append timestep
            timesteps.append(num_mask)
            # Generate mask
            mask_arr = np.random.choice(D, num_mask, replace=False) # Generates array of len num_mask
            index_arr = np.arange(0, max_len) #index array [1...seq_len]
            mask = np.isin(index_arr, mask_arr, invert=False).reshape(index_arr.shape) # mask bools indices specified by mask_arr
            # Mask inputs
            mask = torch.tensor(mask, dtype=torch.bool)
            masks.append(mask)
            x_t = ~mask * x + mask * mask_id
            src.append(x_t)
            #print(x_t)
        # PAD out
        src = _pad(src, self.alphabet.padding_idx)
        masks = _pad(masks*1,0) #, self.seq_length, 0)
        tokenized = _pad(sample, self.alphabet.padding_idx)
        return (src.to(torch.long), torch.tensor(timesteps), tokenized.to(torch.long), masks)


class ESMOAMaskCollaterMSA(object):
    "Wrapped for OA Collater to operate on ESM MSA w/ ESM alphabet and batch converter/tokens"
    def __init__(self, alphabet, num_seqs=64):
        self.alphabet= alphabet
        self.batch_converter = alphabet.get_batch_converter()
        self.num_seqs = num_seqs
    def __call__(self, msa_batch):
        input_data = [("seq"+str(i), seq) for i, seq in enumerate(msa_batch[0])]
        batch_labels, batch_strs, sample = self.batch_converter(input_data)
        #print([len(seq) for seq in batch_strs[0]])
        tgt = [[[self.alphabet.get_idx(c) for c in [*seq]] for seq in msa] for msa in batch_strs]
        #tgt = sample
        #print(sample[0][0])
        #print(tgt[0][0])
        #print("CLS, EOS INDEX", self.alphabet.cls_idx, self.alphabet.eos_idx)

        #print(batch_strs[0][0])
        #print([[''.join([self.alphabet.get_tok(s) for s in seq]) for seq in tgt[0]]])

        src = tgt.copy()
        #tgt = torch.Tensor(tgt).long()
        longest_msa = 0
        for i,x in enumerate(src):
            x = torch.Tensor(x)
            length, depth = x.shape
            x = x.flatten()
            # Randomly generate timestep and indices to mask
            D = len(x) # D should have the same dimensions as each sequence length
            t = np.random.randint(1, D) # randomly sample timestep
            num_mask = (D-t+1) # from OA-ARMS
            # Generate mask
            mask_idx = np.random.choice(D, num_mask, replace=False)
            x[mask_idx] = self.alphabet.mask_idx
            x = x.reshape(length, depth)
            src[i] = x
            longest_msa = max(depth, longest_msa)
            #print(x_t)
        # PAD out
        src = torch.stack(src) # No batches #_pad_msa(src, self.num_seqs, self.alphabet.padding_idx, longest_msa)
        tgt = torch.tensor(tgt)
        # print(src.shape, tgt.shape)
        # print(src[0][0], tgt[0][0])
        #print([[''.join([self.alphabet.get_tok(s) for s in seq]) for seq in src[0]]])
        #print([[''.join([self.alphabet.get_tok(s) for s in seq]) for seq in tgt[0]]])
        masks = (src == self.alphabet.mask_idx)
        return (src.to(torch.long), tgt, masks)