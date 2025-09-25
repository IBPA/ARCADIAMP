
# The AMP Sequence Novelty Evaluator
This module evaluates the sequence novelty of the AMP candidates.
Inputs are the AMP candidates and the reference AMPs, and the output is the similarity and the identity of the best-aligned reference AMP.

![Figure 1. The overview of the sequence novelty evaluator.](https://github.com/IBPA/ARCDIAMP/blob/main/SequenceNoveltyEvaluation/images/NoveltyEvaluation.png)

Two metrics -- similarity and identity -- are used for evaluating the sequence novelty of the AMP candidates. **A novel AMP sequence should have low similarity and low identity compared to any published AMPs.**

 1. **Similarity**
 An AMP candidate is aligned to the reference AMP one by one using [Needleman-Wunsch Algorithm](https://doi.org/10.1016/0022-2836%2870%2990057-4) with [BLOSUM62](https://www.pnas.org/doi/abs/10.1073/pnas.89.22.10915) substitution matrix first. The summation of the substitution score of each aligned residue is the raw similarity score. In this example, the score is 32.
 ![Figure 2. The calculation of the raw similarity score (AMP candidate aligned to a well-known AMP).](https://github.com/IBPA/ARCDIAMP/blob/main/SequenceNoveltyEvaluation/images/RawSimilarity.png)
In general, the raw similarity score is higher if the AMP candidate is longer. To normalize the raw similarity score, it will be divided by the raw similarity score of self-alignment (i.e., AMP candidate aligned to itself). In this example, the self-aligned raw similarity score is 120.
![Figure 3. The calculation of the raw similarity score (AMP candidate aligned to itself).](https://github.com/IBPA/ARCDIAMP/blob/main/SequenceNoveltyEvaluation/images/FinalSimilarity.png)
The normalized similarity is 32/120 = 0.27.

 3. **Identity**
 In the example, the well-known AMP is a subsequence (and substring) of the AMP candidates. We do not want to select the AMP candidate that contains well-known AMP sequences or is a subsequence of the well-known AMP sequence. Therefore, an identity score that is the ratio of the identical residue in the aligned region (the first aligned residue to the last aligned residue, the shaped part in Figure 2) is defined. In this example, the identity is 1.00 (100%) because all of the residues are identical in the two sequences in the aligned region.

## 1. Directory
There is a simple sub-repository. All input files are stored in the `data` directory.

 - Input:
	 - `AMPCandidates.csv`: The AMP candidates for sequence novelty evaluation.
		 - Only one column (no need to be the first column), `Sequence`, is required for storing the amino acid sequences of the AMP candidates.
		 - All other columns are optional.
	 - `ReferenceAMPs.csv`: The Reference AMPs (Usually published, well-known AMPs).
		 - Two columns are necessary (no need to be the first two columns):
			 - `Sequence`: The amino acid sequences of the reference AMPs
			 - `ID`: The identifier of the reference AMPs (usually the AMP database ID)
		 - All other columns are optional.
 - Output:
	 - `AlignedResult.csv` (The default output filename)
		 - It contains the following columns:
			 - `Candidate`: The AMP candidate
			 - `Best Aligned AMP`: The Best Aligned Reference AMP that yields the highest similarity after being aligned to the AMP candidate.
			 - `Best Aligned AMP ID`: The ID of the Best Aligned Reference AMP.
			 - `Similarity`: The similarity score of the alignment between the AMP candidate and the Best Aligned Reference AMP.
			 - `Identity`: The identity score of the alignment between the AMP candidate and the Best Aligned Reference AMP.
		 - The remaining columns are the same as the input AMP candidate file (e.g., `AMPCandidates.csv`).


## 2. Getting Started
The Python package must be installed before training the model and predicting the MICs using this model.

### 2a. Python Package Installation:
Go to the root directory of this model, and then install the required packages.
```python
#Python 3.9
pip install -r requirements.txt
```
The [Conda environment](https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html) is suggested so that you can set up an environment specifically for this model.
```python
conda create --name test_sequence_novelty_evaluation python=3.9
conda activate test_sequence_novelty_evaluation 
pip install -r requirements.txt
```

### 2b. Sequence Novelty Evaluation:
Run the following command to evaluate the similarity and the identity of the AMP candidates in `AMPCandidates.csv` file:
```python
python SequenceNoveltyEvaluation.py --AMP_candidate_file AMPCandidatesTest.csv --Reference_AMP_file ReferenceAMPs.csv --output_file AlignedResult.csv --n_jobs=64 --verbose_parallel 5
```
The arguments of the Python file are listed as follows:

 - `--AMP_candidate_file`: The file that stores AMP candidates.
 - `--Reference_AMP_file`: The file that stores Reference AMPs.
 - `--output_file`: The output aligned results file path.
 - `--n_jobs`: The number of threads for parallel computing (i.e., Aligned multiple AMP candidates to the well-known AMPs at the same time).
 - `-verbose_parallel`: Show the progress (Please refer to the [`joblib` documents](https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html) for details).


## 3. Authors

 - **ChengEn Tan**  @https://github.com/bigghost2054

## 4. Contact

For any questions, please contact us at  [tagkopouloslab@ucdavis.edu](mailto:tagkopouloslab@ucdavis.edu).

## 5. Citation

 -  Needleman, S. B. & Wunsch, C. D. A general method applicable to the search for similarities in the amino acid sequence of two proteins. _Journal of Molecular Biology_ **48**, 443–453 (1970)
 - Henikoff, S. & Henikoff, J. G. Amino acid substitution matrices from protein blocks. _Proceedings of the National Academy of Sciences_ **89**, 10915–10919 (1992).

## 6. License

The entire project is licensed under the Apache 2.0 License. Please see the  [LICENSE](https://github.com/IBPA/ARCADIAMP/blob/main/LICENSE)  file for details.



> Written with [StackEdit](https://stackedit.io/).
