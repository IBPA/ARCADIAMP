"""
Novelty Evaluation Module for ARCADIAMP

This module provides functions to evaluate the novelty of generated peptide candidates
by comparing them against known AMP sequences using sequence alignment and identity metrics.

Key Functions:
- eval_identity: Calculate sequence identity from alignment results
- levenshtein_similarity: Compute Levenshtein-based sequence similarity
- is_novel: Determine if a candidate peptide is novel based on similarity and identity thresholds

Usage:
    from Bio.Align import PairwiseAligner
    from Bio.Align import substitution_matrices
    import Levenshtein
    from NoveltyEvaluation import is_novel, eval_identity
    
    # Set up aligner
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    
    # Check novelty
    is_candidate_novel = is_novel(aligner, candidate_seq, accepted_seqs, known_seqs, 0.45, 0.65)
"""

try:
    import Levenshtein
except ImportError:
    print("Warning: python-Levenshtein not found. Install with: pip install python-Levenshtein")
    Levenshtein = None


def eval_identity(score_alignment):
    """
    Calculate sequence identity from pairwise alignment results.
    
    This function computes the percentage of identical residues between two aligned sequences,
    accounting for gaps and alignment fragments.
    
    Args:
        score_alignment: Bio.Align alignment object containing alignment information
        
    Returns:
        float: Identity ratio between 0.0 and 1.0, where 1.0 means 100% identity
        
    Raises:
        Exception: If alignment fragments have unexpected gap patterns
    """
    if len(score_alignment[0].aligned) == 0:
        return 0.0

    fragment_num = len(score_alignment[0].aligned[0])
    cur_score = 0
    whole_aligned_length = 0

    last_fragment_A = None
    last_fragment_B = None
    
    for i in range(fragment_num):
        gap_len_A = None
        gap_len_B = None

        # Process sequence A fragments
        if last_fragment_A is None:
            last_fragment_A = score_alignment[0].aligned[0][i]
        else:
            if last_fragment_A[1] == score_alignment[0].aligned[0][i][0]:
                gap_len_A = 0
            else:
                gap_len_A = score_alignment[0].aligned[0][i][0] - last_fragment_A[1]
            
            last_fragment_A = score_alignment[0].aligned[0][i]

        # Process sequence B fragments
        if last_fragment_B is None:
            last_fragment_B = score_alignment[0].aligned[1][i]
        else:
            if last_fragment_B[1] == score_alignment[0].aligned[1][i][0]:
                gap_len_B = 0
            else:
                gap_len_B = score_alignment[0].aligned[1][i][0] - last_fragment_B[1]

            last_fragment_B = score_alignment[0].aligned[1][i]

        # Check for valid gap patterns and add gap length to total
        if gap_len_A is not None:
            if min(gap_len_A, gap_len_B) > 0 or max(gap_len_A, gap_len_B) == 0:
                print(f"Alignment error detected:")
                print(f"Alignment: {score_alignment[0]}")
                print(f"Aligned A: {score_alignment[0].aligned[0]}")
                print(f"Aligned B: {score_alignment[0].aligned[1]}")
                raise Exception("Invalid gap pattern in alignment")
            whole_aligned_length += max(gap_len_A, gap_len_B)

        # Extract aligned portions and count matches
        aligned_part_A = score_alignment.sequences[0][
            score_alignment[0].aligned[0][i][0]:score_alignment[0].aligned[0][i][1]
        ]
        aligned_part_B = score_alignment.sequences[1][
            score_alignment[0].aligned[1][i][0]:score_alignment[0].aligned[1][i][1]
        ]

        whole_aligned_length += len(aligned_part_A)
        
        # Count identical positions
        for j in range(len(aligned_part_A)):
            if aligned_part_A[j] == aligned_part_B[j]:
                cur_score += 1

    # Return identity ratio
    if cur_score == 0 and whole_aligned_length == 0:
        return 0.0
    return cur_score / whole_aligned_length if whole_aligned_length > 0 else 0.0


def levenshtein_similarity(seq1, seq2):
    """
    Calculate Levenshtein-based sequence similarity.
    
    This function computes similarity as 1 - (edit_distance / max_length),
    providing a normalized similarity score between 0 and 1.
    
    Args:
        seq1 (str): First sequence
        seq2 (str): Second sequence
        
    Returns:
        float: Similarity score between 0.0 and 1.0, where 1.0 means identical sequences
        
    Note:
        Requires python-Levenshtein package. If not available, function will return 0.
    """
    if Levenshtein is None:
        print("Warning: Levenshtein module not available, returning 0 similarity")
        return 0.0
        
    if not seq1 or not seq2:
        return 0.0
        
    dist = Levenshtein.distance(seq1, seq2)
    max_len = max(len(seq1), len(seq2))
    return 1 - (dist / max_len) if max_len > 0 else 0.0


def is_novel(aligner, candidate, accepted, known, threshold, identity_threshold):
    """
    Determine if a candidate peptide is novel based on similarity and identity criteria.
    
    This function evaluates novelty by comparing a candidate sequence against both 
    previously accepted sequences and known reference sequences using alignment-based
    similarity and identity metrics.
    
    Args:
        aligner: Bio.Align.PairwiseAligner object configured for sequence alignment
        candidate (str): Candidate peptide sequence to evaluate
        accepted (list): List of previously accepted peptide sequences
        known (list): List of known reference peptide sequences
        threshold (float): Similarity threshold (0-1). Candidates above this are rejected
        identity_threshold (float): Identity threshold (0-1). Candidates above this are rejected
        
    Returns:
        bool: True if the candidate is novel (passes both thresholds), False otherwise
        
    Notes:
        - Lower thresholds mean stricter novelty requirements
        - Function prints rejection reasons when candidates fail thresholds
        - Uses alignment scoring normalized by self-alignment score
    """
    # Get self-alignment score for normalization
    score_self = aligner.align(candidate, candidate)
    if not score_self or score_self.score == 0:
        return False
    
    cur_best_similarity = 0.0
    cur_best_alignment = None
    
    # Compare against all existing sequences (accepted + known)
    for existing in accepted + known:
        score_alignment = aligner.align(candidate, existing)
        if not score_alignment:
            continue
            
        # Calculate normalized similarity score
        cur_similarity_score = score_alignment.score / score_self.score

        # Track best (highest) similarity
        if cur_best_similarity < cur_similarity_score:
            cur_best_similarity = cur_similarity_score
            cur_best_alignment = score_alignment

    # Check similarity threshold
    if cur_best_similarity >= threshold:
        print(f"Similarity filter failed: {cur_best_similarity:.4f} >= {threshold}")
        return False

    # Check identity threshold using best alignment
    if cur_best_alignment is not None:
        cur_identity_ratio = eval_identity(cur_best_alignment)
        if cur_identity_ratio >= identity_threshold:
            print(f"Identity filter failed: {cur_identity_ratio:.4f} >= {identity_threshold}")
            return False
        
    return True
