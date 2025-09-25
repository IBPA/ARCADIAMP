def eval_identity(score_alignment):
    if len(score_alignment[0].aligned) == 0:
        return 0

    fragment_num = len(score_alignment[0].aligned[0])
    cur_score = 0
    whole_aligned_length = 0

    last_fragment_A = None
    last_fragment_B = None
    
    for i in range(fragment_num):
        gap_len_A = None
        gap_len_B = None

        if last_fragment_A is None:
            last_fragment_A = score_alignment[0].aligned[0][i]
        else:
            if last_fragment_A[1] == score_alignment[0].aligned[0][i][0]:
                gap_len_A = 0
            else:
                gap_len_A = score_alignment[0].aligned[0][i][0] - last_fragment_A[1]
            
            last_fragment_A = score_alignment[0].aligned[0][i]

        if last_fragment_B is None:
            last_fragment_B = score_alignment[0].aligned[1][i]
        else:
            if last_fragment_B[1] == score_alignment[0].aligned[1][i][0]:
                gap_len_B = 0
            else:
                gap_len_B = score_alignment[0].aligned[1][i][0] - last_fragment_B[1]

            last_fragment_B = score_alignment[0].aligned[1][i]

        if not (gap_len_A is None):
            if min(gap_len_A, gap_len_B) > 0 or max(gap_len_A, gap_len_B) == 0:
                print(score_alignment[0])
                print(score_alignment[0].aligned[0])
                print(score_alignment[0].aligned[1])
                raise('!')
            whole_aligned_length = whole_aligned_length + max(gap_len_A, gap_len_B)

        aligned_part_A = score_alignment.sequences[0][score_alignment[0].aligned[0][i][0]:score_alignment[0].aligned[0][i][1]]
        aligned_part_B = score_alignment.sequences[1][score_alignment[0].aligned[1][i][0]:score_alignment[0].aligned[1][i][1]]

        #print(aligned_part_A)
        #print(aligned_part_B)
        whole_aligned_length = whole_aligned_length + len(aligned_part_A)
        
        for j in range(len(aligned_part_A)):
            if aligned_part_A[j] == aligned_part_B[j]:
                cur_score = cur_score + 1

    if cur_score == 0 and whole_aligned_length == 0:
        return 0
    return cur_score / whole_aligned_length
    

def levenshtein_similarity(seq1, seq2):
    dist = Levenshtein.distance(seq1, seq2)
    max_len = max(len(seq1), len(seq2))
    return 1 - (dist / max_len) if max_len > 0 else 0

def is_novel(aligner, candidate, accepted, known, threshold, identity_threshold):
    
    score_self = aligner.align(candidate, candidate)
    cur_best_similarity = 0
    cur_best_alignment = None
    for existing in accepted + known:
        score_alignment = aligner.align(candidate, existing)
        cur_similarity_score = score_alignment.score / score_self.score

        if cur_best_similarity < cur_similarity_score:
            cur_best_similarity = cur_similarity_score
            cur_best_alignment = score_alignment
            
        #if levenshtein_similarity(candidate, existing) > threshold:
        #    return False

    if cur_best_similarity >= threshold:
        print("Similarity Fail:" + str(cur_best_similarity))
        return False

    cur_identity_ratio = eval_identity(cur_best_alignment)
    if cur_identity_ratio >= identity_threshold:
        print("Identity Fail:" + str(cur_identity_ratio))
        return False
        
    return True
