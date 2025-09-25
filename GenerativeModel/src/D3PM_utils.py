"""
D3PM Utilities Module for ARCADIAMP

This module provides utility functions for the D3PM (Discrete Denoising Diffusion Probabilistic Models)
implementation used in the ARCADIAMP generative model pipeline.

Key Components:
- Tokenizer: Handles sequence tokenization and detokenization
- Matrix operations: BLOSUM matrix loading and processing
- Diffusion schedules: Beta schedules for the diffusion process
- File I/O utilities: FASTA parsing and sequence processing

Dependencies:
- torch, numpy, pandas
- evodiff and sequence_models packages
- sklearn for matrix normalization

Author: ARCADIAMP Team
"""

import torch
import evodiff
import numpy as np
from sequence_models.constants import MASK, MSA_PAD, MSA_ALPHABET, MSA_AAS, GAP, START, STOP
from evodiff.constants import BLOSUM_ALPHABET
from sklearn.preprocessing import normalize
import itertools
from collections import Counter, OrderedDict
import csv
import pandas as pd
import subprocess
import os
import urllib


def loadMatrix(path):
    """
    Load a BLOSUM substitution matrix from file.
    
    Adapted from https://pypi.org/project/blosum/
    Reads a BLOSUM matrix in NCBI format like:
    https://www.ncbi.nlm.nih.gov/IEB/ToolBox/C_DOC/lxr/source/data/BLOSUM62
    
    Args:
        path (str): Path to BLOSUM matrix file
        
    Returns:
        dict: Dictionary mapping amino acid pairs to substitution scores
        
    Raises:
        EOFError: If the matrix file is malformed or incomplete
    """
    with open(path, "r") as f:
        content = f.readlines()

    blosumDict = {}
    header = True
    
    for line in content:
        line = line.strip()

        # Skip comment lines starting with semicolon
        if line.startswith(";"):
            continue

        linelist = line.split()

        # Extract amino acid labels from header row
        if header:
            labelslist = linelist
            header = False
            continue

        # Validate row length matches header
        if not len(linelist) == len(labelslist) + 1:
            raise EOFError(f"BLOSUM file row length mismatch: {len(linelist)} vs {len(labelslist) + 1}")

        # Build dictionary mapping AA pairs to scores
        for index, lab in enumerate(labelslist, start=1):
            blosumDict[f"{linelist[0]}{lab}"] = float(linelist[index])

    # Validate matrix is square
    if not len(blosumDict) == len(labelslist) ** 2:
        raise EOFError(f"BLOSUM matrix not square: {len(blosumDict)} entries for {len(labelslist)} AAs")
        
    return blosumDict


def cumprod_matrix(a):
    """
    Compute cumulative product of transition matrices for diffusion process.
    
    Takes a list of transition matrices and outputs the cumulative products (Q_bar) 
    at each timestep, which represent the noise schedule progression.
    
    Args:
        a (list): List of transition matrices (torch tensors)
        
    Returns:
        list: List of cumulative product matrices
    """
    a_bar = [a[0]]  # Initialize with first matrix
    start = a[0]
    
    for i in range(len(a) - 1):
        a_prod_temp = torch.mm(start, a[i + 1])
        start = a_prod_temp
        a_bar.append(a_prod_temp)
        
    return a_bar


def softmax(x):
    """
    Compute softmax function over input array.
    
    Args:
        x (np.array): Input array
        
    Returns:
        np.array: Softmax-normalized array
    """
    exp_x = np.exp(x - np.max(x))  # Numerical stability
    return exp_x / np.sum(exp_x, axis=0)


def double_stochastic(q):
    """
    Make a matrix doubly stochastic through iterative normalization.
    
    A doubly stochastic matrix has rows and columns that sum to 1.
    This is achieved through alternating row and column normalization.
    
    Args:
        q (np.array): Input matrix to normalize
        
    Returns:
        np.array: Doubly stochastic matrix
    """
    q_norm = normalize(q, axis=1, norm='l1')  # Row normalization
    
    # Iterate until convergence (columns also sum to 1)
    while not np.isclose(np.min(np.sum(q_norm, axis=0)), 1):
        q_norm = normalize(q_norm, axis=0, norm='l1')  # Column normalization
        q_norm = normalize(q_norm, axis=1, norm='l1')  # Row normalization
        
    return q_norm


def _beta_schedule(num_timesteps, schedule='linear', start=1e-5, end=0.999, max_val=8):
    """
    Generate beta schedule for diffusion process variance.
    
    Different schedules control how noise is added over diffusion timesteps.
    
    Args:
        num_timesteps (int): Number of diffusion timesteps
        schedule (str): Schedule type - 'linear', 'sohl-dickstein', 'cosine', 'exp'
        start (float): Starting value for variance
        end (float): Ending value for variance  
        max_val (float): Maximum value for exponential schedule
        
    Returns:
        torch.Tensor: Beta values for each timestep
        
    Raises:
        ValueError: If schedule type is not recognized
    """
    if schedule == 'linear':
        betas = torch.linspace(start, end, num_timesteps)
    elif schedule == 'sohl-dickstein':
        betas = torch.linspace(0, num_timesteps-1, num_timesteps)
        betas = 1 / (num_timesteps - betas + 1)
    elif schedule == "cosine":
        betas = torch.linspace(np.pi / 2, 0, num_timesteps)
        betas = torch.cos(betas) * (end - start) + start
    elif schedule == "exp":
        betas = torch.linspace(0, max_val, num_timesteps)
        betas = torch.exp(betas) * (end - start) + start
    else:
        raise ValueError("Must select a valid schedule: ['linear', 'sohl-dickstein', 'cosine', 'exp']")
        
    return betas

def read_fasta(fasta_path, seq_file, info_file, index_file):
    """
    Parse FASTA file and extract sequences with corresponding index files.
    
    This function processes a FASTA file and creates separate files for sequences,
    headers, and indices. This only needs to be run once to clean/prepare data.
    
    Args:
        fasta_path (str): Path to input FASTA file
        seq_file (str): Output path for sequences
        info_file (str): Output path for sequence headers/info
        index_file (str): Output path for sequence indices
    """
    with open(fasta_path) as f_in, \
         open(seq_file, 'w') as f_out, \
         open(info_file, 'w') as info_out, \
         open(index_file, 'w') as i_out:
        
        current_seq = ''
        index = 0
        
        for line in f_in:
            if line.startswith('>'):
                # Write index and header info for previous sequence
                if index > 0:
                    f_out.write(current_seq + "\n")
                    
                i_out.write(str(index) + "\n")
                info_out.write(line)
                index += 1
                current_seq = ''
            else:
                # Accumulate sequence data (remove newline)
                current_seq += line.strip()
        
        # Write the last sequence
        if current_seq:
            f_out.write(current_seq + "\n")


def parse_fasta(seq_file, idx):
    """
    Extract a specific sequence from processed sequence file by index.
    
    Args:
        seq_file (str): Path to processed sequence file
        idx (int): Zero-based index of sequence to extract
        
    Returns:
        str: Sequence at the specified index
    """
    sequence = ''
    
    with open(seq_file) as f_in:
        for line_num, line in enumerate(f_in):
            if line_num == idx:
                sequence = line.strip()
                break
                
    return sequence


class Tokenizer(object):
    """
    Sequence tokenizer for converting between strings and token indices.
    
    This class handles tokenization of protein sequences for the D3PM model,
    supporting both multiple sequence alignments (MSAs) and individual sequences.
    
    Attributes:
        alphabet (list): Amino acid alphabet used for tokenization
        all_aas (list): All amino acids including special tokens
        pad, mask, gap, start, stop (str): Special tokens
        sequences (bool): Whether to use sequence mode (no gaps) vs MSA mode
        K (int): Vocabulary size (number of tokens)
        
    Args:
        protein_alphabet: Protein alphabet to use (default: MSA_ALPHABET)
        pad, mask, gap, start, stop: Special token characters
        path_to_blosum (str, optional): Path to BLOSUM matrix file
        sequences (bool): If True, exclude gaps for sequence-only models
    """
    
    def __init__(self, protein_alphabet=MSA_ALPHABET, pad=MSA_PAD, mask=MASK, 
                 all_aas=MSA_AAS, gap=GAP, start=START, stop=STOP, 
                 path_to_blosum=None, sequences=False):
        
        self.alphabet = list("".join(protein_alphabet))
        self.all_aas = list("".join(all_aas))
        self.pad = pad
        self.mask = mask
        self.gap = gap
        self.start = start
        self.stop = stop
        
        # Create bidirectional mapping between characters and indices
        self.a_to_i = {aa: i for i, aa in enumerate(self.alphabet)}
        self.i_to_a = np.array(self.alphabet)
        
        # Load BLOSUM matrix if provided
        if path_to_blosum is not None:
            self.matrix = loadMatrix(path_to_blosum)
            self.matrix_dict = dict(self.matrix)
        
        self.sequences = sequences
        self.K = len(self.all_aas)
        
        # For sequence models, exclude gaps from vocabulary
        if self.sequences:
            self.K = len(self.all_aas[:-1])  # Remove gaps

    @property
    def pad_id(self):
        """Get token ID for padding character."""
        return self.tokenize([self.pad])[0]

    @property
    def mask_id(self):
        """Get token ID for mask character."""
        return self.tokenize([self.mask])[0]

    @property
    def gap_id(self):
        """Get token ID for gap character."""
        return self.tokenize([self.gap])[0]

    @property
    def start_id(self):
        """Get token ID for start character."""
        return self.tokenize([self.start])[0]

    @property
    def stop_id(self):
        """Get token ID for stop character."""
        return self.tokenize([self.stop])[0]

    def q_blosum(self):
        """
        Create Q matrix from BLOSUM substitution matrix for diffusion process.
        
        Converts the BLOSUM matrix to a transition matrix suitable for D3PM,
        applying softmax and double stochastic normalization.
        
        Returns:
            torch.Tensor: Transition matrix based on BLOSUM scores
        """
        if not hasattr(self, 'matrix_dict'):
            raise ValueError("BLOSUM matrix not loaded. Provide path_to_blosum in constructor.")
            
        # Reshape BLOSUM scores into matrix format
        q = np.array(list(self.matrix_dict.values()))
        q = q.reshape((len(self.all_aas), len(self.all_aas)))
        
        # Apply softmax and make doubly stochastic
        q = softmax(q)
        q = double_stochastic(q)
        q = torch.tensor(q)
        
        # Reorder matrix based on MSA_ALPHABET ordering
        new_q = q.clone()
        i2_to_a = np.array(list(BLOSUM_ALPHABET))
        
        for i, row in enumerate(new_q):
            for j, value in enumerate(row):
                key = i2_to_a[i], i2_to_a[j]
                new_indices = [self.a_to_i[k] for k in key]
                new_q[new_indices[0], new_indices[1]] = q[i, j]
        
        # For sequence models, remove gap dimension
        if self.sequences:
            new_q = new_q[:-1, :-1]
            
        return new_q

    def q_blosum_schedule(self, timesteps=500, schedule='exp', max_val=6):
        """
        Generate BLOSUM-based diffusion schedule.
        
        Creates time-dependent transition matrices based on BLOSUM scores
        for the diffusion process.
        
        Args:
            timesteps (int): Number of diffusion timesteps
            schedule (str): Beta schedule type for noise progression
            max_val (float): Maximum value for exponential schedule
            
        Returns:
            tuple: (Q_prod, Q_t) - Cumulative products and step matrices
        """
        print(f"Using {schedule} schedule")
        q = self.q_blosum()
        betas = _beta_schedule(timesteps, schedule=schedule, max_val=max_val)
        betas = betas / betas.max() + 1/timesteps
        
        Q_t = []  # Step-wise transition matrices
        
        for i in range(timesteps):
            # Off-diagonal elements scaled by beta and BLOSUM scores
            q_non_diag = torch.ones((self.K, self.K)) * q * betas[i]
            
            # Diagonal elements ensure rows sum to 1
            norm_constant = (1 - q_non_diag.sum(axis=0))
            q_diag = torch.eye(self.K) * norm_constant
            
            R = q_diag + q_non_diag
            Q_t.append(R)
        
        # Compute cumulative products
        Q_prod = cumprod_matrix(Q_t)
        Q_prod = torch.stack(Q_prod)
        Q_t = torch.stack(Q_t)
        
        return Q_prod, Q_t

    def q_random_schedule(self, timesteps=500, schedule='sohl-dickstein'):
        """
        Generate uniform random diffusion schedule.
        
        Creates time-dependent transition matrices with uniform off-diagonal
        transitions for the diffusion process.
        
        Args:
            timesteps (int): Number of diffusion timesteps
            schedule (str): Beta schedule type
            
        Returns:
            tuple: (Q_prod, Q_t) - Cumulative products and step matrices
        """
        print(f"Using {schedule} schedule")
        betas = _beta_schedule(timesteps, schedule=schedule)
        Q_t = []
        
        for i in range(len(betas)):
            # Uniform off-diagonal transitions
            q_non_diag = torch.ones((self.K, self.K)) / self.K * betas[i]
            
            # Diagonal elements to ensure proper normalization
            norm_constant = (1 - q_non_diag.sum(axis=0))
            q_diag = torch.eye(self.K) * norm_constant
            
            R = q_diag + q_non_diag
            Q_t.append(R)
        
        Q_prod = cumprod_matrix(Q_t)
        Q_prod = torch.stack(Q_prod)
        Q_t = torch.stack(Q_t)
        
        return Q_prod, Q_t

    def tokenize(self, seq):
        """
        Convert sequence to token indices.
        
        Args:
            seq (list or str): Sequence to tokenize (expects list format)
            
        Returns:
            np.array: Array of token indices
        """
        if isinstance(seq, str):
            return np.array([self.a_to_i[a] for a in seq])
        else:
            return np.array([self.a_to_i[a] for a in seq[0]])  # For nested lists

    def tokenizeMSA(self, seq):
        """
        Convert MSA sequence to token indices (non-nested format).
        
        Args:
            seq (str): Sequence to tokenize
            
        Returns:
            np.array: Array of token indices
        """
        return np.array([self.a_to_i[a] for a in seq])

    def untokenize(self, x):
        """
        Convert token indices back to sequence string.
        
        Args:
            x (torch.Tensor or array-like): Token indices to convert
            
        Returns:
            str: Sequence string
        """
        if torch.is_tensor(x):
            return "".join([self.i_to_a[int(t.item())] for t in x])
        else:
            return "".join([self.i_to_a[t] for t in x])

    def one_hot(self, tokenized):
        """
        Convert tokenized sequence to one-hot encoding.
        
        Args:
            tokenized (torch.Tensor): Token indices
            
        Returns:
            torch.Tensor: One-hot encoded tensor
        """
        x_onehot = torch.nn.functional.one_hot(tokenized, num_classes=self.K)
        return x_onehot.to(torch.float)

    def undo_one_hot(self, x_onehot):
        """
        Convert one-hot encoding back to token indices.
        
        Args:
            x_onehot (torch.Tensor): One-hot encoded tensor
            
        Returns:
            list: List of token indices
        """
        tokenized = [np.where(r == 1)[0] for r in x_onehot]
        return tokenized

# Utility functions for sequence processing and analysis

def parse_txt(fasta_file):
    """
    Read sequences from text file output (e.g., from PGP models).
    
    Args:
        fasta_file (str): Path to text file containing sequences
        
    Returns:
        list: List of sequence strings
    """
    train_seqs = []
    
    with open(fasta_file, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            if len(row) >= 1 and not row[0].startswith('>'):
                train_seqs.append(str(row[0]))
                
    return train_seqs


def normalize_list(values):
    """
    Normalize a list of values to sum to 1.
    
    Args:
        values (list): List of numeric values
        
    Returns:
        list: Normalized values that sum to 1
    """
    total = sum(values)
    return [item / total for item in values] if total > 0 else values


def csv_to_dict(generate_file):
    """
    Parse generated sequences from CSV and count amino acid frequencies.
    
    Args:
        generate_file (str): Path to CSV file with generated sequences
        
    Returns:
        OrderedDict: Amino acid counts in standard order
    """
    seqs = ''
    
    with open(generate_file, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            if len(row) >= 1 and not row[0].startswith('>'):
                seqs += str(row[0])

    # Initialize counter with all amino acids
    aminos_gen = Counter({
        'A': 0, 'M': 0, 'R': 0, 'T': 0, 'D': 0, 'Y': 0, 'P': 0, 'F': 0, 
        'L': 0, 'E': 0, 'W': 0, 'I': 0, 'N': 0, 'S': 0, 'K': 0, 'Q': 0, 
        'H': 0, 'V': 0, 'G': 0, 'C': 0, 'X': 0, 'B': 0, 'Z': 0, 'U': 0, 
        'O': 0, 'J': 0, '-': 0
    })
    aminos_gen.update(seqs)

    # Return in standard order
    order_of_keys = [
        'A', 'M', 'R', 'T', 'D', 'Y', 'P', 'F', 'L', 'E', 'W', 'I', 'N', 'S',
        'K', 'Q', 'H', 'V', 'G', 'C', 'X', 'B', 'Z', 'J', 'O', 'U', '-'
    ]
    list_of_tuples = [(key, aminos_gen[key]) for key in order_of_keys]
    
    return OrderedDict(list_of_tuples)


def download_model(model_name):
    """
    Download pre-trained model from Zenodo repository.
    
    Args:
        model_name (str): Name of model to download
        
    Returns:
        dict: Model state dictionary
        
    Raises:
        Exception: If model cannot be downloaded
    """
    if model_name == 'carp-38M':
        url = "https://zenodo.org/record/6564798/files/carp_38M.pt?download=1"
    elif model_name == 'carp-640M':
        url = "https://zenodo.org/record/6564798/files/carp_640M.pt?download=1"
    else:
        url = f"https://zenodo.org/record/8045076/files/{model_name}.tar?download=1"
    
    try:
        state_dict = torch.hub.load_state_dict_from_url(
            url, progress=True, map_location=torch.device('cpu')
        )
    except urllib.error.HTTPError as e:
        raise Exception(f"Could not load {url}. Check if model name '{model_name}' is correct.")
    
    return state_dict


# Additional utility functions for MSA analysis and matrix operations
# (Keeping relevant functions but removing overly specialized ones)

def get_matrix(all_pairs, all_aa_pairs, alphabet):
    """
    Build substitution matrix from amino acid pairs.
    
    Args:
        all_pairs (list): Observed amino acid pairs
        all_aa_pairs (list): All possible amino acid pairs
        alphabet (list): Amino acid alphabet
        
    Returns:
        np.array: Substitution matrix
    """
    count_map = {}
    
    # Count observed pairs
    for pair in all_pairs:
        count_map[pair] = count_map.get(pair, 0) + (1 / 63)
    
    # Add zero counts for unobserved pairs
    for aa_pair in all_aa_pairs:
        if aa_pair not in count_map:
            count_map[aa_pair] = 0
    
    # Convert to matrix format
    sorted_dict = {k: count_map[k] for k in sorted(count_map.keys())}
    matrix_values = list(sorted_dict.values())
    matrix = np.asarray(matrix_values).reshape(len(alphabet), len(alphabet))
    
    return matrix


def normalize_matrix(data, alphabet):
    """
    Normalize substitution matrix and extract key statistics.
    
    Args:
        data (np.array): Raw substitution matrix
        alphabet (list): Amino acid alphabet
        
    Returns:
        tuple: (normalized_table, matrix_values, diagonal_values)
    """
    alpha_labels = list(alphabet)
    table = pd.DataFrame(data, index=alpha_labels, columns=alpha_labels)
    
    # Column-wise normalization
    table = table / table.sum(axis=0)
    table.fillna(0, inplace=True)
    
    table_vals = table.values
    table_diag_vals = np.diag(table)
    
    return table, table_vals, table_diag_vals