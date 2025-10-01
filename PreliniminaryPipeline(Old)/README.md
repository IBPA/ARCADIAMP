
# ARCADIAMP: An AMP First Pipeline
The pipeline has two different versions. They shared the same generative model (with more training data in the second version of the pipeline). 
This is first version where we tried to clasify the AMP candidates but later we moved to D3PM_prediction at [D3PM model](https://github.com/IBPA/arcadiamp-new/tree/master/D3PM_prediction)

## 1. Sub-Repositories
Each component (including the entire pipeline) has its own sub-repository in this project. 

 - The MIC predictors
	 - The Ensemble MIC Predictor (The first version of the pipeline): It contains four components:
		 - The model by Huang et al:[`Huang_et_al`](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/Huang_et_al/README.md)
		 - The Amplify model:[`Amplify`](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/Amplify/README.md)
		 - The APIN model:[`APIN`](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/APIN/README.md)
		 - The GRAMPA model:[`GRAMPA`](https://github.com/IBPA/ARCDIAMP/blob/main/FirstPhasePipeline/EnsembleMICPredictor/GRAMPA/README.md)
	 - *ESM2 model (The second version of the pipeline): (Not Ready)*
 - The sequence novelty evaluation module: [`SequenceNoveltyEvaluation`](https://github.com/IBPA/ARCDIAMP/blob/main/SequenceNoveltyEvaluation/README.md)

