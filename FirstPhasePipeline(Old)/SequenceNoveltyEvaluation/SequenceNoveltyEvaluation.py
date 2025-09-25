from Bio.Align import PairwiseAligner
from Bio.Align import substitution_matrices
import pandas as pd
from joblib import Parallel, delayed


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

        print(aligned_part_A)
        print(aligned_part_B)
        whole_aligned_length = whole_aligned_length + len(aligned_part_A)
        
        for j in range(len(aligned_part_A)):
            if aligned_part_A[j] == aligned_part_B[j]:
                cur_score = cur_score + 1

    if cur_score == 0 and whole_aligned_length == 0:
        return 0
    return cur_score / whole_aligned_length

def do_align(cur_candidate, pd_well_known_amp):
    print(cur_candidate)
    cur_best_aligned_amp = ""
    cur_best_aligned_amp_id = ""
    cur_highest_similarity_score = 0
    cur_best_alignment = None
    
    score_self = aligner.align(cur_candidate, cur_candidate)
    
    for i in range(pd_well_known_amp.shape[0]):
        cur_well_known_amp = pd_well_known_amp['Sequence'].iloc[i]
        cur_well_known_amp_id = pd_well_known_amp['ID'].iloc[i]
        
        if cur_candidate == cur_well_known_amp:
            continue
        score_alignment = aligner.align(cur_candidate, cur_well_known_amp)
        cur_similarity_score = score_alignment.score / score_self.score

        if cur_similarity_score > cur_highest_similarity_score:
            cur_best_aligned_amp = cur_well_known_amp
            cur_best_aligned_amp_id = cur_well_known_amp_id
            cur_highest_similarity_score = cur_similarity_score
            cur_best_alignment = score_alignment

    cur_identity_ratio = eval_identity(cur_best_alignment)

    results = {}
    results['cur_best_aligned_amp'] = cur_best_aligned_amp
    results['cur_best_aligned_amp_id'] = cur_best_aligned_amp_id
    results['cur_highest_similarity_score'] = cur_highest_similarity_score
    results['cur_identity_ratio'] = cur_identity_ratio
    return results


if __name__ == '__main__':

    aligner = PairwiseAligner()
    aligner.internal_gap_score = -11
    aligner.internal_extend_gap_score = -1
    aligner.left_open_gap_score = 0
    aligner.left_extend_gap_score = 0
    aligner.right_open_gap_score = 0
    aligner.right_extend_gap_score = 0

    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")

    parser = argparse.ArgumentParser()
    parser.add_argument('--AMP_candidate_file', type=str, help='AMP Candidate File (in csv)', required=True)
    parser.add_argument('--Reference_AMP_file', type=str, help='Reference AMP File (in csv)', required=True)
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--verbose_parallel', type=int, default=0)
    parser.add_argument('--output_file', type=str, required=True)
    args = parser.parse_args() 
    
    best_aligned_amp = []
    highest_similarity_score = []
    identity_ratio = []
    
    pd_candidates = pd.read_csv(args.AMP_candidate_file)
    pd_well_known_amp = pd.read_csv(args.Reference_AMP_file)


    results = Parallel(n_jobs=args.n_jobs, verbose=args.verbose_parallel)(delayed(do_align)(sequence, pd_well_known_amp) for sequence in pd_candidates.loc[:,"Sequence"])

    for cur_item in results:
        best_aligned_amp.append(cur_item['cur_best_aligned_amp'])
        best_aligned_amp_id.append(cur_item['cur_best_aligned_amp_id'])
        highest_similarity_score.append(cur_item['cur_highest_similarity_score'])
        identity_ratio.append(cur_item['cur_identity_ratio'])

    pd_result = pd.DataFrame({"Candidate":pd_candidates.loc[:,"Sequence"],"Best Aligned AMP" : best_aligned_amp,
                          "Best Aligned AMP ID" : best_aligned_amp_id, "Similarity":highest_similarity_score,"Identity Ratio":identity_ratio})
    pd_result = pd.concat([pd_result, pd_candidates],axis=1)
    pd_result.to_csv(args.output_file)